#include <cstdio>
#include <vector>

#include "miniserve/scheduler.h"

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

static std::vector<Request> Workload() {
  std::vector<Request> reqs;
  for (int i = 0; i < 12; ++i) {
    Request r;
    r.prompt.assign(20 + i * 3, 'a' + i % 26);
    r.max_new_tokens = 4 + (i * 7) % 28;  // 长短不一
    r.arrival_step = i;
    reqs.push_back(r);
  }
  return reqs;
}

int main() {
  ModelConfig mc;
  mc.d_model = 64;
  mc.num_layers = 2;
  mc.num_heads = 4;
  mc.max_positions = 256;
  auto eng = Engine::CreateRandom(mc, 5);
  CHECK(eng.ok());

  SchedulerConfig sc;
  sc.max_running = 4;
  sc.num_blocks = 128;
  sc.block_tokens = 8;

  sc.sched = SchedMode::kStatic;
  sc.kv = KvMode::kContiguous;
  Metrics stat = Scheduler(*eng.value, sc).Run(Workload());
  CHECK(stat.completed_requests == 12);

  sc.sched = SchedMode::kIteration;
  Metrics iter = Scheduler(*eng.value, sc).Run(Workload());
  CHECK(iter.completed_requests == 12);
  CHECK(iter.idle_slot_steps == 0);
  CHECK(stat.idle_slot_steps > 0);  // 静态批处理空转真实存在
  CHECK(iter.total_steps <= stat.total_steps);

  sc.kv = KvMode::kPaged;
  sc.prefix_sharing = true;
  Metrics paged = Scheduler(*eng.value, sc).Run(Workload());
  CHECK(paged.completed_requests == 12);
  CHECK(paged.total_generated_tokens == iter.total_generated_tokens);

  // 块池极小：抢占发生且最终全部完成（重算恢复）
  sc.num_blocks = 24;
  sc.max_running = 6;
  Metrics tight = Scheduler(*eng.value, sc).Run(Workload());
  CHECK(tight.completed_requests == 12);
  std::printf("tight pool preemptions=%d steps=%ld\n", tight.preemptions,
              tight.total_steps);

  // 分叉请求
  std::vector<Request> fork_reqs;
  Request fr;
  fr.prompt.assign(30, 'x');
  fr.max_new_tokens = 10;
  fr.branches = 4;
  fork_reqs.push_back(fr);
  sc.num_blocks = 128;
  Metrics forked = Scheduler(*eng.value, sc).Run(fork_reqs);
  CHECK(forked.completed_requests == 1);
  CHECK(forked.completed_sequences == 4);

  std::printf("static steps=%ld idle=%ld | iter steps=%ld | paged waste=%ld/%d\n",
              stat.total_steps, stat.idle_slot_steps, iter.total_steps,
              paged.peak_wasted_slots, paged.peak_kv_token_slots);
  std::printf("all %d checks passed\n", g_checks);
  return 0;
}
