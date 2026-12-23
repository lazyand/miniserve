#include "miniserve/block_manager.h"

#include <algorithm>
#include <cstring>
#include <limits>

namespace miniserve {

Result<BlockManager> BlockManager::Create(BlockManagerConfig cfg) {
  const bool block_ok = cfg.block_tokens == 4 || cfg.block_tokens == 8 ||
                        cfg.block_tokens == 16 || cfg.block_tokens == 32;
  if (!block_ok || cfg.num_blocks <= 0 || cfg.num_layers <= 0 ||
      cfg.num_heads <= 0 || cfg.head_dim <= 0) {
    return Result<BlockManager>::Err(Error::kConfigError);
  }
  __int128 elems = static_cast<__int128>(cfg.num_blocks) * cfg.num_layers * 2 *
                   cfg.block_tokens * cfg.num_heads * cfg.head_dim;
  if (elems > std::numeric_limits<size_t>::max() / sizeof(float)) {
    return Result<BlockManager>::Err(Error::kConfigError);
  }
  BlockManager bm(cfg);
  bm.blocks_.resize(cfg.num_blocks);
  bm.kv_.assign(static_cast<size_t>(elems), 0.0f);
  return Result<BlockManager>::Ok(std::move(bm));
}

uint64_t BlockManager::BlockHash(uint64_t parent_hash,
                                 std::span<const uint8_t> tokens) {
  uint64_t h = 1469598103934665603ULL;  // FNV-1a offset basis
  auto mix = [&h](uint64_t v) {
    for (int i = 0; i < 8; ++i) {
      h ^= (v >> (i * 8)) & 0xff;
      h *= 1099511628211ULL;
    }
  };
  mix(parent_hash);
  for (uint8_t t : tokens) {
    h ^= t;
    h *= 1099511628211ULL;
  }
  return h;
}

bool BlockManager::EvictOneCached() {
  BlockId victim = -1;
  uint64_t oldest = std::numeric_limits<uint64_t>::max();
  for (BlockId i = 0; i < cfg_.num_blocks; ++i) {
    const Block& b = blocks_[i];
    if (b.in_index && b.seq_refs == 0 && b.last_used < oldest) {
      oldest = b.last_used;
      victim = i;
    }
  }
  if (victim < 0) return false;
  for (auto it = index_.begin(); it != index_.end(); ++it) {
    if (it->second.block == victim) {
      index_.erase(it);
      break;
    }
  }
  blocks_[victim].in_index = false;
  ++stats_.prefix_evictions;
  return true;
}

Result<BlockId> BlockManager::AllocateRaw() {
  for (BlockId i = 0; i < cfg_.num_blocks; ++i) {
    if (!blocks_[i].allocated()) {
      blocks_[i].seq_refs = 1;
      blocks_[i].last_used = ++clock_;
      return Result<BlockId>::Ok(i);
    }
  }
  return Result<BlockId>::Err(Error::kOutOfBlocks);
}

Result<BlockId> BlockManager::Allocate() {
  auto r = AllocateRaw();
  if (r.ok()) return r;
  if (EvictOneCached()) return AllocateRaw();
  return Result<BlockId>::Err(Error::kOutOfBlocks);
}

Result<void> BlockManager::Retain(BlockId b) {
  if (b < 0 || b >= cfg_.num_blocks || !blocks_[b].allocated()) {
    return Result<void>::Err(Error::kInvalidArgument);
  }
  ++blocks_[b].seq_refs;
  blocks_[b].last_used = ++clock_;
  return Result<void>::Ok();
}

Result<void> BlockManager::Release(BlockId b) {
  if (b < 0 || b >= cfg_.num_blocks || blocks_[b].seq_refs <= 0) {
    return Result<void>::Err(Error::kInvalidArgument);
  }
  --blocks_[b].seq_refs;  // 归零且在索引中 -> 纯缓存块；未登记 -> 空闲
  return Result<void>::Ok();
}

Result<std::optional<BlockId>> BlockManager::LookupPrefix(
    uint64_t parent_hash, std::span<const uint8_t> tokens) {
  if (static_cast<int>(tokens.size()) != cfg_.block_tokens) {
    return Result<std::optional<BlockId>>::Err(Error::kInvalidArgument);
  }
  if (!cfg_.prefix_sharing) {
    ++stats_.prefix_misses;
    return Result<std::optional<BlockId>>::Ok(std::nullopt);
  }
  uint64_t key = BlockHash(parent_hash, tokens);
  auto it = index_.find(key);
  if (it == index_.end() ||
      !std::equal(it->second.tokens.begin(), it->second.tokens.end(),
                  tokens.begin(), tokens.end())) {
    ++stats_.prefix_misses;
    return Result<std::optional<BlockId>>::Ok(std::nullopt);
  }
  BlockId b = it->second.block;
  ++blocks_[b].seq_refs;
  blocks_[b].last_used = ++clock_;
  ++stats_.prefix_hits;
  return Result<std::optional<BlockId>>::Ok(b);
}

Result<BlockId> BlockManager::RegisterPrefix(uint64_t parent_hash,
                                             std::span<const uint8_t> tokens,
                                             BlockId block) {
  if (static_cast<int>(tokens.size()) != cfg_.block_tokens || block < 0 ||
      block >= cfg_.num_blocks || blocks_[block].seq_refs <= 0) {
    return Result<BlockId>::Err(Error::kInvalidArgument);
  }
  if (!cfg_.prefix_sharing) return Result<BlockId>::Ok(block);
  uint64_t key = BlockHash(parent_hash, tokens);
  auto it = index_.find(key);
  if (it == index_.end()) {
    blocks_[block].in_index = true;  // 先建立索引引用
    blocks_[block].last_used = ++clock_;
    index_.emplace(key, IndexEntry{block, {tokens.begin(), tokens.end()}});
    return Result<BlockId>::Ok(block);
  }
  BlockId existing = it->second.block;
  if (existing == block) return Result<BlockId>::Ok(block);
  ++blocks_[existing].seq_refs;  // 先 retain 已有块，调用方换块表后 Release(block)
  blocks_[existing].last_used = ++clock_;
  return Result<BlockId>::Ok(existing);
}

Result<BlockId> BlockManager::CowIfShared(BlockId tail) {
  if (tail < 0 || tail >= cfg_.num_blocks || blocks_[tail].seq_refs <= 0) {
    return Result<BlockId>::Err(Error::kInvalidArgument);
  }
  if (blocks_[tail].seq_refs == 1) return Result<BlockId>::Ok(tail);
  auto fresh = Allocate();
  if (!fresh.ok()) return fresh;  // 原共享关系不变
  const size_t per_block = static_cast<size_t>(cfg_.num_layers) * 2 *
                           cfg_.block_tokens * cfg_.num_heads * cfg_.head_dim;
  std::memcpy(&kv_[static_cast<size_t>(*fresh.value) * per_block],
              &kv_[static_cast<size_t>(tail) * per_block],
              per_block * sizeof(float));
  --blocks_[tail].seq_refs;
  ++stats_.cow_count;
  return fresh;
}

std::span<float> BlockManager::BlockView(BlockId b, int layer, bool is_k) {
  const size_t per_block = static_cast<size_t>(cfg_.num_layers) * 2 *
                           cfg_.block_tokens * cfg_.num_heads * cfg_.head_dim;
  const size_t per_layer = static_cast<size_t>(2) * cfg_.block_tokens *
                           cfg_.num_heads * cfg_.head_dim;
  const size_t half = per_layer / 2;
  size_t off = static_cast<size_t>(b) * per_block + layer * per_layer +
               (is_k ? 0 : half);
  return {&kv_[off], half};
}

int BlockManager::seq_refs(BlockId b) const {
  if (b < 0 || b >= cfg_.num_blocks) return -1;
  return blocks_[b].seq_refs;
}
bool BlockManager::in_index(BlockId b) const {
  if (b < 0 || b >= cfg_.num_blocks) return false;
  return blocks_[b].in_index;
}

BlockStats BlockManager::stats() const {
  BlockStats s = stats_;
  s.free_blocks = 0;
  s.cached_blocks = 0;
  for (const Block& b : blocks_) {
    if (!b.allocated()) ++s.free_blocks;
    if (b.in_index && b.seq_refs == 0) ++s.cached_blocks;
  }
  return s;
}

bool BlockManager::CheckInvariants(std::string* why) const {
  auto fail = [why](const char* msg) {
    if (why) *why = msg;
    return false;
  };
  int indexed = 0;
  for (BlockId i = 0; i < cfg_.num_blocks; ++i) {
    const Block& b = blocks_[i];
    if (b.seq_refs < 0) return fail("negative seq_refs");
    if (b.in_index) ++indexed;
  }
  if (indexed != static_cast<int>(index_.size())) {
    return fail("in_index count != index size");
  }
  for (const auto& [key, entry] : index_) {
    if (entry.block < 0 || entry.block >= cfg_.num_blocks ||
        !blocks_[entry.block].in_index) {
      return fail("index entry points to non-indexed block");
    }
    if (static_cast<int>(entry.tokens.size()) != cfg_.block_tokens) {
      return fail("index entry not a full block");
    }
  }
  return true;
}

}  // namespace miniserve
