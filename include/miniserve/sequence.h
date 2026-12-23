#pragma once
#include <cstdint>
#include <span>
#include <vector>

#include "miniserve/block_manager.h"
#include "miniserve/engine.h"

namespace miniserve {

// 一条 Sequence 的块表与历史。块表归本对象所有（SPEC §1 所有权），
// 析构时释放全部块引用。调度器阶段四在此之上加状态机。
class PagedSequence {
 public:
  PagedSequence(BlockManager& bm, ModelConfig model) : bm_(bm), model_(model) {}
  ~PagedSequence();
  PagedSequence(const PagedSequence&) = delete;
  PagedSequence& operator=(const PagedSequence&) = delete;
  PagedSequence(PagedSequence&& other) noexcept;
  PagedSequence& operator=(PagedSequence&&) = delete;

  // Prefill：逐满块查前缀缓存，命中复用，未命中部分真算并登记满块。
  // 全命中时只读重算末 token 产生首 logits。返回首 logits。
  Result<std::vector<float>> Prefill(const Engine& engine,
                                     std::span<const uint8_t> prompt);
  // Decode 一步：写入 token 的 KV（共享尾块先 COW），返回其 logits。
  Result<std::vector<float>> AppendToken(const Engine& engine, uint8_t token);
  // 分叉：复制块表并 retain 全部块，历史共享；之后各自 Append 触发 COW。
  PagedSequence Fork();

  int kv_len() const { return kv_len_; }
  const std::vector<BlockId>& block_table() const { return table_; }
  const std::vector<uint8_t>& history() const { return history_; }
  int prefix_hit_tokens() const { return prefix_hit_tokens_; }

 private:
  Result<void> EnsureCapacityFor(int pos);  // 保证 pos 位置可写（分配/COW）
  BlockManager& bm_;
  ModelConfig model_;
  std::vector<BlockId> table_;
  std::vector<uint8_t> history_;
  int kv_len_ = 0;
  int prefix_hit_tokens_ = 0;
};

}  // namespace miniserve
