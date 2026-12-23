#pragma once
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace miniserve {

enum class Error {
  kInvalidArgument,
  kOutOfBlocks,
  kConfigError,
};

template <typename T>
struct Result {
  std::optional<T> value;
  std::optional<Error> error;
  bool ok() const { return value.has_value(); }
  static Result Ok(T v) { return {std::move(v), std::nullopt}; }
  static Result Err(Error e) { return {std::nullopt, e}; }
};
template <>
struct Result<void> {
  std::optional<Error> error;
  bool ok() const { return !error.has_value(); }
  static Result Ok() { return {std::nullopt}; }
  static Result Err(Error e) { return {e}; }
};

using BlockId = int32_t;
inline constexpr uint64_t kRootHash = 0x9e3779b97f4a7c15ULL;

struct BlockManagerConfig {
  int block_tokens = 16;
  int num_blocks = 1024;
  int num_layers = 4;
  int num_heads = 4;
  int head_dim = 64;
  bool prefix_sharing = true;
};

struct BlockStats {
  int free_blocks = 0;
  int cached_blocks = 0;   // seq_refs==0 且在索引中
  uint64_t prefix_hits = 0;
  uint64_t prefix_misses = 0;
  uint64_t prefix_evictions = 0;
  uint64_t cow_count = 0;
};

// 物理块池 + 引用计数 + 持久前缀缓存 + COW。合同见 docs/SPEC.md §2。
// 单线程调用；块表归 Sequence 所有，本类只处理 BlockId。
class BlockManager {
 public:
  static Result<BlockManager> Create(BlockManagerConfig cfg);
  BlockManager(BlockManager&&) = default;
  BlockManager& operator=(BlockManager&&) = default;
  BlockManager(const BlockManager&) = delete;
  BlockManager& operator=(const BlockManager&) = delete;

  // 分配一块，seq_refs=1。无空闲时先 LRU 淘汰纯缓存块。
  Result<BlockId> Allocate();
  // Sequence 引用增减。对空闲/未知块返回 kInvalidArgument 且状态不变。
  Result<void> Retain(BlockId b);
  Result<void> Release(BlockId b);

  // 前缀缓存：只接受完整块。命中返回 BlockId 并 seq_refs+1。
  Result<std::optional<BlockId>> LookupPrefix(uint64_t parent_hash,
                                              std::span<const uint8_t> tokens);
  // 登记满块。键不存在：建立索引引用，返回 block。
  // 键已存在 E：先 seq_refs(E)+1，再返回 E，调用方随后换块表并 Release(block)。
  Result<BlockId> RegisterPrefix(uint64_t parent_hash,
                                 std::span<const uint8_t> tokens, BlockId block);

  // 尾块 seq_refs>1 时 COW：复制整块 KV 到新块，原块 seq_refs-1，
  // 返回新 BlockId（seq_refs=1）；不共享时原样返回。
  Result<BlockId> CowIfShared(BlockId tail);

  // KV 视图：[block_tokens][num_heads][head_dim]，is_k 选 K/V。
  std::span<float> BlockView(BlockId b, int layer, bool is_k);

  int seq_refs(BlockId b) const;
  bool in_index(BlockId b) const;
  BlockStats stats() const;
  const BlockManagerConfig& config() const { return cfg_; }

  // 不变量自检：块守恒、引用计数公式、索引块 seq_refs/in_index 一致。
  bool CheckInvariants(std::string* why = nullptr) const;

  static uint64_t BlockHash(uint64_t parent_hash, std::span<const uint8_t> tokens);

 private:
  explicit BlockManager(BlockManagerConfig cfg) : cfg_(cfg) {}
  struct Block {
    int seq_refs = 0;
    bool in_index = false;
    uint64_t last_used = 0;  // LRU 时钟
    bool allocated() const { return seq_refs > 0 || in_index; }
  };
  struct IndexEntry {
    BlockId block;
    std::vector<uint8_t> tokens;  // 碰撞校验
  };
  Result<BlockId> AllocateRaw();
  bool EvictOneCached();

  BlockManagerConfig cfg_;
  std::vector<Block> blocks_;
  std::vector<float> kv_;  // [num_blocks][num_layers][2][block_tokens][heads][head_dim]
  std::unordered_map<uint64_t, IndexEntry> index_;  // key = BlockHash(parent,tokens)
  uint64_t clock_ = 0;
  BlockStats stats_{};
};

}  // namespace miniserve
