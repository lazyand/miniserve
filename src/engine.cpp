#include "miniserve/engine.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>

namespace miniserve {
namespace {

uint32_t Crc32(const uint8_t* data, size_t len) {
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (int j = 0; j < 8; ++j) {
      crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
  }
  return ~crc;
}

void RmsNorm(std::span<const float> x, std::span<const float> w,
             std::span<float> out) {
  double ss = 0;
  for (float v : x) ss += static_cast<double>(v) * v;
  double scale = 1.0 / std::sqrt(ss / x.size() + 1e-5);
  for (size_t i = 0; i < x.size(); ++i) {
    out[i] = static_cast<float>(x[i] * scale) * w[i];
  }
}

// out[rows][cols] = x[rows][in] * W[cols][in]^T（权重行优先 [out][in]）
void MatVec(std::span<const float> x, std::span<const float> w, int in_dim,
            int out_dim, std::span<float> out) {
  for (int o = 0; o < out_dim; ++o) {
    double acc = 0;
    const float* row = &w[static_cast<size_t>(o) * in_dim];
    for (int i = 0; i < in_dim; ++i) acc += static_cast<double>(x[i]) * row[i];
    out[o] = static_cast<float>(acc);
  }
}

void ApplyRope(std::span<float> v, int pos, int head_dim) {
  for (int i = 0; i + 1 < head_dim; i += 2) {
    double theta = pos * std::pow(10000.0, -static_cast<double>(i) / head_dim);
    double c = std::cos(theta), s = std::sin(theta);
    double a = v[i], b = v[i + 1];
    v[i] = static_cast<float>(a * c - b * s);
    v[i + 1] = static_cast<float>(a * s + b * c);
  }
}

float Silu(float x) { return x / (1.0f + std::exp(-x)); }

}  // namespace

ContiguousKvStore::ContiguousKvStore(ModelConfig cfg, int capacity_positions)
    : cfg_(cfg), capacity_(capacity_positions) {
  data_.assign(static_cast<size_t>(cfg_.num_layers) * 2 * capacity_ *
                   cfg_.num_heads * cfg_.head_dim(),
               0.0f);
}
std::span<float> ContiguousKvStore::Slot(int layer, int pos, bool is_k) {
  size_t half = static_cast<size_t>(cfg_.num_heads) * cfg_.head_dim();
  size_t off = ((static_cast<size_t>(layer) * 2 + (is_k ? 0 : 1)) * capacity_ +
                pos) * half;
  return {&data_[off], half};
}
std::span<const float> ContiguousKvStore::Slot(int layer, int pos,
                                               bool is_k) const {
  size_t half = static_cast<size_t>(cfg_.num_heads) * cfg_.head_dim();
  size_t off = ((static_cast<size_t>(layer) * 2 + (is_k ? 0 : 1)) * capacity_ +
                pos) * half;
  return {&data_[off], half};
}

std::span<float> PagedKvStore::Slot(int layer, int pos, bool is_k) {
  int bt = bm_.config().block_tokens;
  auto view = bm_.BlockView(table_[pos / bt], layer, is_k);
  size_t half = static_cast<size_t>(bm_.config().num_heads) *
                bm_.config().head_dim;
  return view.subspan(static_cast<size_t>(pos % bt) * half, half);
}
std::span<const float> PagedKvStore::Slot(int layer, int pos, bool is_k) const {
  return const_cast<PagedKvStore*>(this)->Slot(layer, pos, is_k);
}

size_t Engine::ExpectedWeights() const {
  const int d = cfg_.d_model, f = cfg_.ffn_dim();
  size_t per_layer = d /*attn_norm*/ + 4ull * d * d /*wq wk wv wo*/ + d +
                     3ull * f * d /*gate up down*/;
  return static_cast<size_t>(cfg_.vocab_size) * d +
         per_layer * cfg_.num_layers + d +
         static_cast<size_t>(cfg_.vocab_size) * d;
}

Result<Engine> Engine::CreateRandom(ModelConfig cfg, uint64_t seed) {
  if (cfg.vocab_size <= 0 || cfg.d_model <= 0 || cfg.num_layers <= 0 ||
      cfg.num_heads <= 0 || cfg.d_model % cfg.num_heads != 0 ||
      cfg.head_dim() % 2 != 0 || cfg.max_positions <= 0) {
    return Result<Engine>::Err(Error::kConfigError);
  }
  Engine e(cfg, {});
  e.weights_.resize(e.ExpectedWeights());
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> dist(0.0f, 0.02f);
  for (float& w : e.weights_) w = dist(rng);
  // Norm 权重初始化为 1：定位每层 attn_norm/mlp_norm 与 final_norm。
  const int d = cfg.d_model, f = cfg.ffn_dim();
  size_t off = static_cast<size_t>(cfg.vocab_size) * d;
  size_t per_layer = d + 4ull * d * d + d + 3ull * f * d;
  for (int l = 0; l < cfg.num_layers; ++l) {
    std::fill_n(&e.weights_[off + l * per_layer], d, 1.0f);
    std::fill_n(&e.weights_[off + l * per_layer + d + 4ull * d * d], d, 1.0f);
  }
  std::fill_n(&e.weights_[off + per_layer * cfg.num_layers], d, 1.0f);
  return Result<Engine>::Ok(std::move(e));
}

Result<std::vector<float>> Engine::Forward(std::span<const uint8_t> tokens,
                                           int start_pos, KvStore& kv,
                                           bool write_kv) const {
  const int d = cfg_.d_model, hd = cfg_.head_dim(), nh = cfg_.num_heads;
  const int f = cfg_.ffn_dim();
  const int n = static_cast<int>(tokens.size());
  if (n == 0 || start_pos < 0 || start_pos + n > cfg_.max_positions) {
    return Result<std::vector<float>>::Err(Error::kInvalidArgument);
  }
  const float* w = weights_.data();
  const float* tok_emb = w;
  size_t off = static_cast<size_t>(cfg_.vocab_size) * d;
  const size_t per_layer = d + 4ull * d * d + d + 3ull * f * d;

  std::vector<float> x(static_cast<size_t>(n) * d);
  for (int i = 0; i < n; ++i) {
    std::memcpy(&x[static_cast<size_t>(i) * d],
                &tok_emb[static_cast<size_t>(tokens[i]) * d],
                d * sizeof(float));
  }

  std::vector<float> normed(d), q(d), kvec(d), vvec(d), attn_out(d), proj(d);
  std::vector<float> gate(f), up(f), hidden(f), down(d);

  for (int layer = 0; layer < cfg_.num_layers; ++layer) {
    const float* lw = w + off + layer * per_layer;
    const float* attn_norm = lw;
    const float* wq = lw + d;
    const float* wk = wq + static_cast<size_t>(d) * d;
    const float* wv = wk + static_cast<size_t>(d) * d;
    const float* wo = wv + static_cast<size_t>(d) * d;
    const float* mlp_norm = wo + static_cast<size_t>(d) * d;
    const float* w_gate = mlp_norm + d;
    const float* w_up = w_gate + static_cast<size_t>(f) * d;
    const float* w_down = w_up + static_cast<size_t>(f) * d;

    for (int i = 0; i < n; ++i) {
      const int pos = start_pos + i;
      std::span<float> xi(&x[static_cast<size_t>(i) * d], d);
      RmsNorm(xi, {attn_norm, static_cast<size_t>(d)}, normed);
      MatVec(normed, {wq, static_cast<size_t>(d) * d}, d, d, q);
      MatVec(normed, {wk, static_cast<size_t>(d) * d}, d, d, kvec);
      MatVec(normed, {wv, static_cast<size_t>(d) * d}, d, d, vvec);
      for (int h = 0; h < nh; ++h) {
        ApplyRope(std::span<float>(&q[h * hd], hd), pos, hd);
        ApplyRope(std::span<float>(&kvec[h * hd], hd), pos, hd);
      }
      if (write_kv) {
        std::memcpy(kv.Slot(layer, pos, true).data(), kvec.data(),
                    d * sizeof(float));
        std::memcpy(kv.Slot(layer, pos, false).data(), vvec.data(),
                    d * sizeof(float));
      }
      // 因果注意力：读取 [0, pos] 的 KV（只读重算时含当前位置已有 KV）。
      std::fill(attn_out.begin(), attn_out.end(), 0.0f);
      const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
      for (int h = 0; h < nh; ++h) {
        std::vector<double> scores(pos + 1);
        double mx = -1e30;
        for (int t = 0; t <= pos; ++t) {
          auto ks = kv.Slot(layer, t, true);
          double acc = 0;
          for (int j = 0; j < hd; ++j) {
            acc += static_cast<double>(q[h * hd + j]) * ks[h * hd + j];
          }
          scores[t] = acc * scale;
          mx = std::max(mx, scores[t]);
        }
        double denom = 0;
        for (double& s : scores) {
          s = std::exp(s - mx);
          denom += s;
        }
        for (int t = 0; t <= pos; ++t) {
          auto vs = kv.Slot(layer, t, false);
          double p = scores[t] / denom;
          for (int j = 0; j < hd; ++j) {
            attn_out[h * hd + j] += static_cast<float>(p * vs[h * hd + j]);
          }
        }
      }
      MatVec(attn_out, {wo, static_cast<size_t>(d) * d}, d, d, proj);
      for (int j = 0; j < d; ++j) xi[j] += proj[j];

      RmsNorm(xi, {mlp_norm, static_cast<size_t>(d)}, normed);
      MatVec(normed, {w_gate, static_cast<size_t>(f) * d}, d, f, gate);
      MatVec(normed, {w_up, static_cast<size_t>(f) * d}, d, f, up);
      for (int j = 0; j < f; ++j) hidden[j] = Silu(gate[j]) * up[j];
      MatVec(hidden, {w_down, static_cast<size_t>(d) * f}, f, d, down);
      for (int j = 0; j < d; ++j) xi[j] += down[j];
    }
  }

  const float* final_norm = w + off + per_layer * cfg_.num_layers;
  const float* lm_head = final_norm + d;
  std::span<float> last(&x[static_cast<size_t>(n - 1) * d], d);
  RmsNorm(last, {final_norm, static_cast<size_t>(d)}, normed);
  std::vector<float> logits(cfg_.vocab_size);
  MatVec(normed, {lm_head, static_cast<size_t>(cfg_.vocab_size) * d}, d,
         cfg_.vocab_size, logits);
  return Result<std::vector<float>>::Ok(std::move(logits));
}

Result<void> Engine::SaveToFile(const std::string& path) const {
  std::ofstream out(path, std::ios::binary);
  if (!out) return Result<void>::Err(Error::kConfigError);
  const char magic[4] = {'M', 'S', 'R', 'V'};
  uint32_t version = 1;
  int32_t dims[5] = {cfg_.vocab_size, cfg_.d_model, cfg_.num_layers,
                     cfg_.num_heads, cfg_.max_positions};
  uint64_t bytes = weights_.size() * sizeof(float);
  uint32_t crc = Crc32(reinterpret_cast<const uint8_t*>(weights_.data()),
                       static_cast<size_t>(bytes));
  out.write(magic, 4);
  out.write(reinterpret_cast<const char*>(&version), 4);
  out.write(reinterpret_cast<const char*>(dims), sizeof(dims));
  out.write(reinterpret_cast<const char*>(&bytes), 8);
  out.write(reinterpret_cast<const char*>(&crc), 4);
  out.write(reinterpret_cast<const char*>(weights_.data()),
            static_cast<std::streamsize>(bytes));
  return out ? Result<void>::Ok() : Result<void>::Err(Error::kConfigError);
}

Result<Engine> Engine::LoadFromFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return Result<Engine>::Err(Error::kConfigError);
  char magic[4];
  uint32_t version = 0;
  int32_t dims[5] = {};
  uint64_t bytes = 0;
  uint32_t crc = 0;
  in.read(magic, 4);
  in.read(reinterpret_cast<char*>(&version), 4);
  in.read(reinterpret_cast<char*>(dims), sizeof(dims));
  in.read(reinterpret_cast<char*>(&bytes), 8);
  in.read(reinterpret_cast<char*>(&crc), 4);
  if (!in || std::memcmp(magic, "MSRV", 4) != 0 || version != 1) {
    return Result<Engine>::Err(Error::kConfigError);
  }
  ModelConfig cfg;
  cfg.vocab_size = dims[0];
  cfg.d_model = dims[1];
  cfg.num_layers = dims[2];
  cfg.num_heads = dims[3];
  cfg.max_positions = dims[4];
  Engine e(cfg, {});
  if (bytes != e.ExpectedWeights() * sizeof(float)) {
    return Result<Engine>::Err(Error::kConfigError);
  }
  e.weights_.resize(e.ExpectedWeights());
  in.read(reinterpret_cast<char*>(e.weights_.data()),
          static_cast<std::streamsize>(bytes));
  if (!in || Crc32(reinterpret_cast<const uint8_t*>(e.weights_.data()),
                   static_cast<size_t>(bytes)) != crc) {
    return Result<Engine>::Err(Error::kConfigError);
  }
  return Result<Engine>::Ok(std::move(e));
}

}  // namespace miniserve
