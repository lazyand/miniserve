#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "miniserve/sequence.h"

namespace miniserve {

enum class SchedMode { kStatic, kIteration };
enum class KvMode { kContiguous, kPaged };

struct SchedulerConfig {
  SchedMode sched = SchedMode::kIteration;
  KvMode kv = KvMode::kPaged;
  bool prefix_sharing = true;
  int max_running = 8;
  int num_blocks = 512;
  int block_tokens = 16;
};

struct Request {
  std::vector<uint8_t> prompt;
  int max_new_tokens = 32;
  int arrival_step = 0;
  int branches = 1;
};

struct Metrics {
  int completed_requests = 0;
  int completed_sequences = 0;
  long total_generated_tokens = 0;
  long total_steps = 0;
  long idle_slot_steps = 0;      // 静态批处理中已完成槽位的空转
  long prefill_tokens_computed = 0;
  int preemptions = 0;
  double wall_ms = 0;
  double avg_latency_steps = 0;  // 到达步 -> 完成步
  int peak_kv_token_slots = 0;   // 峰值预留 KV 位置数（浪费口径分子）
  long peak_wasted_slots = 0;    // 峰值预留 - 实际 kv_len
};

// 单线程核心：静态/迭代调度 × 连续/分页 KV。合同见 docs/SPEC.md §3。
// 到达以步计（负载发生器模拟），计算与内存访问全部真实。
struct SeqSnapshot {
  int req_idx;
  int kv_len;
  bool done;
  std::vector<BlockId> blocks;  // 分页模式的物理块；连续模式为空
};
struct StepSnapshot {
  long step;
  std::vector<SeqSnapshot> running;
  int waiting;
  int free_blocks;
  int cached_blocks;
};
using EventLog = std::vector<StepSnapshot>;

class Scheduler {
 public:
  Scheduler(const Engine& engine, SchedulerConfig cfg);
  Metrics Run(std::vector<Request> requests, EventLog* log = nullptr);

 private:
  struct Seq {
    int req_idx = 0;
    int arrival_step = 0;
    int max_new = 0;
    int generated = 0;
    uint8_t pending = 0;      // 待输入的下一个 token
    bool has_pending = false;
    bool done = false;
    int preempt_count = 0;
    std::vector<uint8_t> history;  // prompt + 已生成（抢占恢复用）
    std::unique_ptr<PagedSequence> paged;
    std::unique_ptr<ContiguousKvStore> contig;
    int kv_len = 0;
  };
  bool Admit(Seq& s);                 // prefill（含分叉前的父序列）
  bool StepDecode(Seq& s);            // false = 块不足需抢占
  void FreeSeq(Seq& s);
  long ReservedSlots(const Seq& s) const;
  const Engine& engine_;
  SchedulerConfig cfg_;
  std::unique_ptr<BlockManager> bm_;
};

}  // namespace miniserve
