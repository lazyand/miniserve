#include "miniserve/sequence.h"

#include <algorithm>

namespace miniserve {

PagedSequence::~PagedSequence() {
  for (BlockId b : table_) bm_.Release(b);
}
PagedSequence::PagedSequence(PagedSequence&& other) noexcept
    : bm_(other.bm_),
      model_(other.model_),
      table_(std::move(other.table_)),
      history_(std::move(other.history_)),
      kv_len_(other.kv_len_),
      prefix_hit_tokens_(other.prefix_hit_tokens_) {
  other.table_.clear();
  other.kv_len_ = 0;
}

Result<void> PagedSequence::EnsureCapacityFor(int pos) {
  const int bt = bm_.config().block_tokens;
  int need_blocks = pos / bt + 1;
  while (static_cast<int>(table_.size()) < need_blocks) {
    auto b = bm_.Allocate();
    if (!b.ok()) return Result<void>::Err(*b.error);
    table_.push_back(*b.value);
  }
  // 写入共享尾块前 COW（满块只读共享不触发）。
  BlockId tail = table_[pos / bt];
  if (bm_.seq_refs(tail) > 1) {
    auto cow = bm_.CowIfShared(tail);
    if (!cow.ok()) return Result<void>::Err(*cow.error);
    table_[pos / bt] = *cow.value;
  }
  return Result<void>::Ok();
}

Result<std::vector<float>> PagedSequence::Prefill(
    const Engine& engine, std::span<const uint8_t> prompt) {
  const int bt = bm_.config().block_tokens;
  const int n = static_cast<int>(prompt.size());
  if (n == 0 || kv_len_ != 0) {
    return Result<std::vector<float>>::Err(Error::kInvalidArgument);
  }
  // 逐满块查前缀缓存，首个未命中后停止（后续块父哈希链已断）。
  uint64_t parent = kRootHash;
  int hit_blocks = 0;
  for (int blk = 0; (blk + 1) * bt <= n; ++blk) {
    auto tokens = prompt.subspan(blk * bt, bt);
    auto hit = bm_.LookupPrefix(parent, tokens);
    if (!hit.ok()) return Result<std::vector<float>>::Err(*hit.error);
    if (!hit.value->has_value()) break;
    table_.push_back(**hit.value);
    ++hit_blocks;
    parent = BlockManager::BlockHash(parent, tokens);
  }
  prefix_hit_tokens_ = hit_blocks * bt;
  history_.assign(prompt.begin(), prompt.end());

  PagedKvStore kv(bm_, table_);
  if (prefix_hit_tokens_ == n) {
    // 全命中：末 token 只读重算，不写 KV、不覆写共享缓存块。
    kv_len_ = n;
    return engine.Forward(prompt.subspan(n - 1, 1), n - 1, kv,
                          /*write_kv=*/false);
  }
  for (int pos = prefix_hit_tokens_; pos < n; ++pos) {
    auto cap = EnsureCapacityFor(pos);
    if (!cap.ok()) return Result<std::vector<float>>::Err(*cap.error);
  }
  auto logits = engine.Forward(prompt.subspan(prefix_hit_tokens_),
                               prefix_hit_tokens_, kv);
  if (!logits.ok()) return logits;
  kv_len_ = n;
  // 登记新算出的满块（重复键按 SPEC 顺序换表释放临时块）。
  parent = kRootHash;
  for (int blk = 0; (blk + 1) * bt <= n; ++blk) {
    auto tokens = prompt.subspan(blk * bt, bt);
    if (blk >= hit_blocks) {
      auto reg = bm_.RegisterPrefix(parent, tokens, table_[blk]);
      if (!reg.ok()) return Result<std::vector<float>>::Err(*reg.error);
      if (*reg.value != table_[blk]) {
        BlockId tmp = table_[blk];
        table_[blk] = *reg.value;
        bm_.Release(tmp);
      }
    }
    parent = BlockManager::BlockHash(parent, tokens);
  }
  return logits;
}

Result<std::vector<float>> PagedSequence::AppendToken(const Engine& engine,
                                                      uint8_t token) {
  auto cap = EnsureCapacityFor(kv_len_);
  if (!cap.ok()) return Result<std::vector<float>>::Err(*cap.error);
  PagedKvStore kv(bm_, table_);
  uint8_t t = token;
  auto logits = engine.Forward(std::span<const uint8_t>(&t, 1), kv_len_, kv);
  if (!logits.ok()) return logits;
  history_.push_back(token);
  ++kv_len_;
  // 尾块刚写满则登记，供后续相同前缀复用。
  const int bt = bm_.config().block_tokens;
  if (kv_len_ % bt == 0) {
    uint64_t parent = kRootHash;
    for (int blk = 0; blk < kv_len_ / bt - 1; ++blk) {
      parent = BlockManager::BlockHash(
          parent, std::span<const uint8_t>(&history_[blk * bt], bt));
    }
    int last = kv_len_ / bt - 1;
    auto reg = bm_.RegisterPrefix(
        parent, std::span<const uint8_t>(&history_[last * bt], bt),
        table_[last]);
    if (reg.ok() && *reg.value != table_[last]) {
      BlockId tmp = table_[last];
      table_[last] = *reg.value;
      bm_.Release(tmp);
    }
  }
  return logits;
}

PagedSequence PagedSequence::Fork() {
  PagedSequence child(bm_, model_);
  child.table_ = table_;
  for (BlockId b : child.table_) bm_.Retain(b);
  child.history_ = history_;
  child.kv_len_ = kv_len_;
  child.prefix_hit_tokens_ = prefix_hit_tokens_;
  return child;
}

}  // namespace miniserve
