#include <cstdio>
#include <random>
#include <vector>

#include "miniserve/scheduler.h"

using namespace miniserve;

// 四组消融：同一负载、同一模型、同一 KV 预算口径。
// 负载发生器模拟到达与长度；计算与内存访问真实。
static std::vector<Request> MakeWorkload() {
  std::mt19937 rng(20261223);
  std::vector<uint8_t> shared_prefix(64);
  for (auto& b : shared_prefix) b = 'a' + rng() % 26;
  std::vector<Request> reqs;
  for (int i = 0; i < 24; ++i) {
    Request r;
    if (i % 2 == 0) r.prompt = shared_prefix;  // 一半共享系统提示前缀
    int extra = 16 + rng() % 64;
    for (int j = 0; j < extra; ++j) r.prompt.push_back('a' + rng() % 26);
    r.max_new_tokens = 16 + rng() % 48;
    r.arrival_step = i * 2;
    reqs.push_back(r);
  }
  // 分叉负载：同 prompt 4 分支（非块对齐，COW 触发）
  Request fork_req;
  fork_req.prompt.assign(shared_prefix.begin(), shared_prefix.begin() + 50);
  fork_req.max_new_tokens = 24;
  fork_req.arrival_step = 10;
  fork_req.branches = 4;
  reqs.push_back(fork_req);
  return reqs;
}

int main() {
  ModelConfig mc;
  mc.d_model = 128;
  mc.num_layers = 2;
  mc.num_heads = 4;
  mc.max_positions = 512;
  auto eng = Engine::CreateRandom(mc, 99);
  if (!eng.ok()) return 1;

  struct Cfg {
    const char* name;
    SchedulerConfig cfg;
  };
  std::vector<Cfg> cfgs;
  SchedulerConfig base;
  base.max_running = 8;
  base.num_blocks = 256;
  base.block_tokens = 16;
  auto add = [&](const char* name, SchedMode s, KvMode k, bool prefix) {
    SchedulerConfig c = base;
    c.sched = s;
    c.kv = k;
    c.prefix_sharing = prefix;
    cfgs.push_back({name, c});
  };
  add("static+contiguous", SchedMode::kStatic, KvMode::kContiguous, false);
  add("iter+contiguous", SchedMode::kIteration, KvMode::kContiguous, false);
  add("iter+paged", SchedMode::kIteration, KvMode::kPaged, false);
  add("iter+paged+prefix", SchedMode::kIteration, KvMode::kPaged, true);

  std::printf("%-20s %8s %9s %9s %8s %8s %9s %7s\n", "config", "wall_ms",
              "tok/s", "avg_lat", "steps", "idle", "prefill", "waste%");
  for (auto& c : cfgs) {
    Scheduler sched(*eng.value, c.cfg);
    Metrics m = sched.Run(MakeWorkload());
    double waste = m.peak_kv_token_slots
                       ? 100.0 * m.peak_wasted_slots / m.peak_kv_token_slots
                       : 0;
    std::printf("%-20s %8.0f %9.0f %9.1f %8ld %8ld %9ld %6.1f%%\n", c.name,
                m.wall_ms, m.total_generated_tokens / (m.wall_ms / 1000.0),
                m.avg_latency_steps, m.total_steps, m.idle_slot_steps,
                m.prefill_tokens_computed, waste);
    std::printf("  completed=%d seqs=%d tokens=%ld preemptions=%d peak_slots=%d\n",
                m.completed_requests, m.completed_sequences,
                m.total_generated_tokens, m.preemptions, m.peak_kv_token_slots);
  }
  return 0;
}
