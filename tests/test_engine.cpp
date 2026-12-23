#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

#include "miniserve/engine.h"

using namespace miniserve;

static int g_checks = 0;
#define CHECK(cond)                                                     \
  do {                                                                  \
    ++g_checks;                                                         \
    if (!(cond)) {                                                      \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return 1;                                                         \
    }                                                                   \
  } while (0)

static ModelConfig Small() {
  ModelConfig c;
  c.vocab_size = 256;
  c.d_model = 64;
  c.num_layers = 2;
  c.num_heads = 4;
  c.max_positions = 128;
  return c;
}

static double MaxDiff(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs((double)a[i] - b[i]));
  return m;
}

int main() {
  auto cfg = Small();
  auto eng = Engine::CreateRandom(cfg, 42);
  CHECK(eng.ok());
  Engine& e = *eng.value;
  std::vector<uint8_t> prompt = {'h', 'e', 'l', 'l', 'o', ' ', 'w', 'o', 'r', 'l', 'd'};

  // 整段 prefill 与逐 token decode 的 logits 一致（KV 语义锚点）
  ContiguousKvStore kv1(cfg, cfg.max_positions);
  auto full = e.Forward(prompt, 0, kv1);
  CHECK(full.ok() && full.value->size() == 256);
  ContiguousKvStore kv2(cfg, cfg.max_positions);
  std::vector<float> last;
  for (size_t i = 0; i < prompt.size(); ++i) {
    auto r = e.Forward(std::span<const uint8_t>(&prompt[i], 1), (int)i, kv2);
    CHECK(r.ok());
    last = *r.value;
  }
  CHECK(MaxDiff(*full.value, last) < 1e-5);

  // 确定性：同种子同输入同输出；logits 有限
  auto eng2 = Engine::CreateRandom(cfg, 42);
  ContiguousKvStore kv3(cfg, cfg.max_positions);
  auto again = eng2.value->Forward(prompt, 0, kv3);
  CHECK(MaxDiff(*full.value, *again.value) == 0.0);
  for (float v : *full.value) CHECK(std::isfinite(v));

  // 只读重算末 token（全前缀命中路径）：不写 KV，结果一致
  auto ro = e.Forward(std::span<const uint8_t>(&prompt.back(), 1),
                      (int)prompt.size() - 1, kv1, /*write_kv=*/false);
  CHECK(ro.ok());
  CHECK(MaxDiff(*full.value, *ro.value) < 1e-5);

  // 坏输入
  ContiguousKvStore kv4(cfg, cfg.max_positions);
  CHECK(!e.Forward({}, 0, kv4).ok());
  CHECK(!e.Forward(prompt, cfg.max_positions, kv4).ok());

  // 权重存取往返 + 损坏拒绝
  const std::string path = "/tmp/miniserve_test_weights.bin";
  CHECK(e.SaveToFile(path).ok());
  auto loaded = Engine::LoadFromFile(path);
  CHECK(loaded.ok());
  ContiguousKvStore kv5(cfg, cfg.max_positions);
  auto lr = loaded.value->Forward(prompt, 0, kv5);
  CHECK(MaxDiff(*full.value, *lr.value) == 0.0);
  {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(-4, std::ios::end);
    char junk[4] = {1, 2, 3, 4};
    f.write(junk, 4);
  }
  CHECK(!Engine::LoadFromFile(path).ok());  // CRC 不符
  CHECK(!Engine::LoadFromFile("/tmp/does_not_exist.bin").ok());

  // 默认规格尺寸可创建（d_model=256, 4 层）
  auto big = Engine::CreateRandom(ModelConfig{}, 7);
  CHECK(big.ok());
  std::printf("default model params: %zu\n", big.value->num_params());

  std::printf("all %d checks passed\n", g_checks);
  return 0;
}
