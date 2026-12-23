#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "miniserve/sequence.h"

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

static double MaxDiff(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs((double)a[i] - b[i]));
  return m;
}

int main() {
  ModelConfig mc;
  mc.d_model = 64;
  mc.num_layers = 2;
  mc.num_heads = 4;
  mc.max_positions = 256;
  auto eng = Engine::CreateRandom(mc, 123);
  CHECK(eng.ok());
  Engine& e = *eng.value;

  BlockManagerConfig bc;
  bc.block_tokens = 4;
  bc.num_blocks = 64;
  bc.num_layers = mc.num_layers;
  bc.num_heads = mc.num_heads;
  bc.head_dim = mc.head_dim();
  auto bm_r = BlockManager::Create(bc);
  CHECK(bm_r.ok());
  BlockManager& bm = *bm_r.value;

  std::string prompt_s = "the quick brown fox jumps over";  // 30 字节，非块对齐
  std::vector<uint8_t> prompt(prompt_s.begin(), prompt_s.end());

  // 连续布局基准
  ContiguousKvStore ckv(mc, mc.max_positions);
  auto base = e.Forward(prompt, 0, ckv);
  CHECK(base.ok());

  // 分页 prefill 与连续 logits 一致（正确性锚点）
  {
    PagedSequence seq(bm, mc);
    auto r = seq.Prefill(e, prompt);
    CHECK(r.ok());
    CHECK(MaxDiff(*base.value, *r.value) < 1e-5);
    CHECK(seq.prefix_hit_tokens() == 0);
    // decode 若干步仍一致
    std::vector<uint8_t> gen = {' ', 't', 'h', 'e', ' ', 'l', 'a', 'z', 'y'};
    std::vector<uint8_t> full = prompt;
    for (uint8_t t : gen) {
      auto step = seq.AppendToken(e, t);
      CHECK(step.ok());
      full.push_back(t);
      ContiguousKvStore tmp(mc, mc.max_positions);
      auto expect = e.Forward(full, 0, tmp);
      CHECK(MaxDiff(*expect.value, *step.value) < 1e-5);
    }
  }
  CHECK(bm.CheckInvariants());

  // 前缀命中：同 prompt 第二次到达，满块全命中、只算尾部，logits 一致
  {
    PagedSequence seq(bm, mc);
    auto r = seq.Prefill(e, prompt);
    CHECK(r.ok());
    CHECK(seq.prefix_hit_tokens() == 28);  // 7 个满块
    CHECK(MaxDiff(*base.value, *r.value) < 1e-5);
  }
  // 全命中（块对齐 prompt）：只读重算末 token
  {
    std::vector<uint8_t> aligned(prompt.begin(), prompt.begin() + 28);
    ContiguousKvStore tmp(mc, mc.max_positions);
    auto expect = e.Forward(aligned, 0, tmp);
    PagedSequence seq(bm, mc);
    auto r = seq.Prefill(e, aligned);
    CHECK(r.ok());
    CHECK(seq.prefix_hit_tokens() == 28);
    CHECK(MaxDiff(*expect.value, *r.value) < 1e-5);
  }
  // 同块不同前文不误命中
  {
    std::string other_s = "XXXXquick brown fox jumps over";
    std::vector<uint8_t> other(other_s.begin(), other_s.end());
    PagedSequence seq(bm, mc);
    auto r = seq.Prefill(e, other);
    CHECK(r.ok());
    CHECK(seq.prefix_hit_tokens() == 0);
    ContiguousKvStore tmp(mc, mc.max_positions);
    auto expect = e.Forward(other, 0, tmp);
    CHECK(MaxDiff(*expect.value, *r.value) < 1e-5);
  }

  // 分叉 COW：共享尾块分叉后各写不同 token，互不污染且与独立运行一致
  {
    uint64_t cow_before = bm.stats().cow_count;
    PagedSequence parent(bm, mc);
    CHECK(parent.Prefill(e, prompt).ok());  // 30 字节，尾块 2/4
    PagedSequence child = parent.Fork();
    auto ra = parent.AppendToken(e, 'A');
    auto rb = child.AppendToken(e, 'B');
    CHECK(ra.ok() && rb.ok());
    CHECK(bm.stats().cow_count > cow_before);  // COW 真实触发
    std::vector<uint8_t> fa = prompt, fb = prompt;
    fa.push_back('A');
    fb.push_back('B');
    ContiguousKvStore t1(mc, mc.max_positions), t2(mc, mc.max_positions);
    CHECK(MaxDiff(*e.Forward(fa, 0, t1).value, *ra.value) < 1e-5);
    CHECK(MaxDiff(*e.Forward(fb, 0, t2).value, *rb.value) < 1e-5);
    // 继续各走几步跨块边界
    for (uint8_t t : {'1', '2', '3', '4', '5'}) {
      CHECK(parent.AppendToken(e, t).ok());
      CHECK(child.AppendToken(e, t).ok());
      fa.push_back(t);
      fb.push_back(t);
    }
    ContiguousKvStore t3(mc, mc.max_positions);
    auto last = parent.AppendToken(e, 'z');
    fa.push_back('z');
    CHECK(MaxDiff(*e.Forward(fa, 0, t3).value, *last.value) < 1e-5);
  }
  CHECK(bm.CheckInvariants());
  std::printf("prefix hits=%llu misses=%llu cow=%llu cached=%d free=%d\n",
              (unsigned long long)bm.stats().prefix_hits,
              (unsigned long long)bm.stats().prefix_misses,
              (unsigned long long)bm.stats().cow_count,
              bm.stats().cached_blocks, bm.stats().free_blocks);
  std::printf("all %d checks passed\n", g_checks);
  return 0;
}
