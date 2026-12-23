#pragma once
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "miniserve/block_manager.h"

namespace miniserve {

struct ModelConfig {
  int vocab_size = 256;
  int d_model = 256;
  int num_layers = 4;
  int num_heads = 4;
  int max_positions = 1536;
  int head_dim() const { return d_model / num_heads; }
  int ffn_dim() const { return 2 * d_model; }
};

// KV 寻址抽象：连续布局与分页布局共用同一套算子，差异只在这里。
// 位置 pos 的 K/V 槽位为 [num_heads][head_dim]。
struct KvStore {
  virtual ~KvStore() = default;
  virtual std::span<float> Slot(int layer, int pos, bool is_k) = 0;
  virtual std::span<const float> Slot(int layer, int pos, bool is_k) const = 0;
};

// 连续布局：每 Sequence 预留 max_positions 位置（基线，复刻旧系统浪费）。
class ContiguousKvStore : public KvStore {
 public:
  ContiguousKvStore(ModelConfig cfg, int capacity_positions);
  std::span<float> Slot(int layer, int pos, bool is_k) override;
  std::span<const float> Slot(int layer, int pos, bool is_k) const override;

 private:
  ModelConfig cfg_;
  int capacity_;
  std::vector<float> data_;  // [layers][2][capacity][heads][head_dim]
};

// 分页布局：经块表 gather 到 BlockManager 的物理块（阶段三启用）。
class PagedKvStore : public KvStore {
 public:
  PagedKvStore(BlockManager& bm, const std::vector<BlockId>& block_table)
      : bm_(bm), table_(block_table) {}
  std::span<float> Slot(int layer, int pos, bool is_k) override;
  std::span<const float> Slot(int layer, int pos, bool is_k) const override;

 private:
  BlockManager& bm_;
  const std::vector<BlockId>& table_;
};

// Pre-norm Transformer：RMSNorm + RoPE + SwiGLU，结构见 docs/SPEC.md §4.1。
class Engine {
 public:
  static Result<Engine> CreateRandom(ModelConfig cfg, uint64_t seed);
  static Result<Engine> LoadFromFile(const std::string& path);
  Result<void> SaveToFile(const std::string& path) const;
  Engine(Engine&&) = default;
  Engine& operator=(Engine&&) = default;
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // 处理 tokens（位置 start_pos..start_pos+n-1），写入 KV（write_kv=false
  // 为全前缀命中时的只读重算），返回最后一个位置的 logits。
  // 前置：start_pos+n <= max_positions；attention 读取 [0, start_pos+n) 的 KV。
  Result<std::vector<float>> Forward(std::span<const uint8_t> tokens,
                                     int start_pos, KvStore& kv,
                                     bool write_kv = true) const;
  const ModelConfig& config() const { return cfg_; }
  size_t num_params() const { return weights_.size(); }

 private:
  Engine(ModelConfig cfg, std::vector<float> weights)
      : cfg_(cfg), weights_(std::move(weights)) {}
  size_t ExpectedWeights() const;
  ModelConfig cfg_;
  std::vector<float> weights_;  // 布局见 SPEC §4.1
};

}  // namespace miniserve
