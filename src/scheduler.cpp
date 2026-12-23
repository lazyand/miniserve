#include "miniserve/scheduler.h"

#include <algorithm>
#include <chrono>

namespace miniserve {
namespace {
uint8_t Argmax(const std::vector<float>& logits) {
  return static_cast<uint8_t>(
      std::max_element(logits.begin(), logits.end()) - logits.begin());
}
}  // namespace

Scheduler::Scheduler(const Engine& engine, SchedulerConfig cfg)
    : engine_(engine), cfg_(cfg) {
  if (cfg_.kv == KvMode::kPaged) {
    BlockManagerConfig bc;
    bc.block_tokens = cfg_.block_tokens;
    bc.num_blocks = cfg_.num_blocks;
    bc.num_layers = engine.config().num_layers;
    bc.num_heads = engine.config().num_heads;
    bc.head_dim = engine.config().head_dim();
    bc.prefix_sharing = cfg_.prefix_sharing;
    auto r = BlockManager::Create(bc);
    bm_ = std::make_unique<BlockManager>(std::move(*r.value));
  }
}

long Scheduler::ReservedSlots(const Seq& s) const {
  if (cfg_.kv == KvMode::kPaged) {
    return s.paged ? static_cast<long>(s.paged->block_table().size()) *
                         cfg_.block_tokens
                   : 0;
  }
  return s.contig ? engine_.config().max_positions : 0;
}

void Scheduler::FreeSeq(Seq& s) {
  s.paged.reset();
  s.contig.reset();
  s.kv_len = 0;
}

bool Scheduler::Admit(Seq& s) {
  if (cfg_.kv == KvMode::kPaged) {
    s.paged = std::make_unique<PagedSequence>(*bm_, engine_.config());
    auto r = s.paged->Prefill(engine_, s.history);
    if (!r.ok()) {
      FreeSeq(s);
      return false;
    }
    s.kv_len = s.paged->kv_len();
    s.pending = Argmax(*r.value);
  } else {
    s.contig = std::make_unique<ContiguousKvStore>(
        engine_.config(), engine_.config().max_positions);
    auto r = engine_.Forward(s.history, 0, *s.contig);
    if (!r.ok()) {
      FreeSeq(s);
      return false;
    }
    s.kv_len = static_cast<int>(s.history.size());
    s.pending = Argmax(*r.value);
  }
  s.has_pending = true;
  return true;
}

bool Scheduler::StepDecode(Seq& s) {
  // pending 是上一步采样出的 token：先计入生成，再作为输入推进。
  s.history.push_back(s.pending);
  ++s.generated;
  if (s.generated >= s.max_new) {
    s.done = true;
    return true;
  }
  Result<std::vector<float>> r = Result<std::vector<float>>::Err(Error::kInvalidArgument);
  if (cfg_.kv == KvMode::kPaged) {
    r = s.paged->AppendToken(engine_, s.pending);
    if (r.ok()) s.kv_len = s.paged->kv_len();
  } else {
    uint8_t t = s.pending;
    r = engine_.Forward(std::span<const uint8_t>(&t, 1), s.kv_len, *s.contig);
    if (r.ok()) ++s.kv_len;
  }
  if (!r.ok()) {  // 块不足：回滚本步记账，等待抢占后重算恢复
    s.history.pop_back();
    --s.generated;
    return false;
  }
  s.pending = Argmax(*r.value);
  return true;
}

Metrics Scheduler::Run(std::vector<Request> requests, EventLog* log) {
  auto t0 = std::chrono::steady_clock::now();
  Metrics m;
  std::vector<Seq> waiting;
  for (int i = 0; i < static_cast<int>(requests.size()); ++i) {
    Seq s;
    s.req_idx = i;
    s.arrival_step = requests[i].arrival_step;
    s.max_new = requests[i].max_new_tokens;
    s.history = requests[i].prompt;
    waiting.push_back(std::move(s));
  }
  std::sort(waiting.begin(), waiting.end(),
            [](const Seq& a, const Seq& b) { return a.arrival_step < b.arrival_step; });
  std::vector<Seq> running;
  std::vector<int> req_remaining(requests.size());
  std::vector<long> req_latency(requests.size(), 0);
  for (size_t i = 0; i < requests.size(); ++i) req_remaining[i] = requests[i].branches;
  long step = 0;

  auto account_peak = [&]() {
    long reserved = 0, used = 0;
    for (const Seq& s : running) {
      if (!s.done) {
        reserved += ReservedSlots(s);
        used += s.kv_len;
      }
    }
    if (reserved > m.peak_kv_token_slots) {
      m.peak_kv_token_slots = static_cast<int>(reserved);
      m.peak_wasted_slots = reserved - used;
    }
  };

  while (!waiting.empty() || !running.empty()) {
    // 准入：迭代模式每步补位；静态模式仅当 running 为空时整批准入。
    bool can_admit = cfg_.sched == SchedMode::kIteration || running.empty();
    if (can_admit) {
      while (static_cast<int>(running.size()) < cfg_.max_running &&
             !waiting.empty() && waiting.front().arrival_step <= step) {
        Seq s = std::move(waiting.front());
        waiting.erase(waiting.begin());
        int branches = requests[s.req_idx].branches;
        if (s.generated == 0 && branches > 1 &&
            cfg_.kv == KvMode::kContiguous) {
          for (int b = 1; b < branches; ++b) {
            Seq extra = Seq{};
            extra.req_idx = s.req_idx;
            extra.arrival_step = s.arrival_step;
            extra.max_new = s.max_new;
            extra.history = s.history;
            extra.generated = -1;
            waiting.insert(waiting.begin(), std::move(extra));
          }
          s.generated = -1;  // 标记已展开，避免重复
          waiting.insert(waiting.begin(), std::move(s));
          continue;
        }
        if (s.generated == 0 && branches > 1 &&
            cfg_.kv == KvMode::kPaged) {
          if (!Admit(s)) {  // 准入失败：放回队首等空间
            waiting.insert(waiting.begin(), std::move(s));
            break;
          }
          m.prefill_tokens_computed +=
              static_cast<long>(s.history.size()) - s.paged->prefix_hit_tokens();
          running.push_back(std::move(s));
          for (int b = 1; b < branches; ++b) {
            if (static_cast<int>(running.size()) >= cfg_.max_running) {
              // 槽位不足的分支回等待队列，准入时经前缀缓存共享
              Seq extra;
              extra.req_idx = running.back().req_idx;
              extra.arrival_step = running.back().arrival_step;
              extra.max_new = running.back().max_new;
              extra.history = requests[extra.req_idx].prompt;
              extra.generated = -1;
              waiting.insert(waiting.begin(), std::move(extra));
              continue;
            }
            Seq child;
            child.req_idx = running.back().req_idx;
            child.arrival_step = running.back().arrival_step;
            child.max_new = running.back().max_new;
            child.history = running.back().history;
            child.pending = running.back().pending;
            child.has_pending = true;
            child.paged = std::make_unique<PagedSequence>(
                running.back().paged->Fork());
            child.kv_len = child.paged->kv_len();
            running.push_back(std::move(child));
          }
        } else {
          long hist = static_cast<long>(s.history.size());
          if (!Admit(s)) {
            waiting.insert(waiting.begin(), std::move(s));
            break;
          }
          m.prefill_tokens_computed +=
              cfg_.kv == KvMode::kPaged
                  ? hist - s.paged->prefix_hit_tokens()
                  : hist;
          running.push_back(std::move(s));
        }
      }
    }
    if (running.empty()) {  // 等下一个到达
      if (!waiting.empty()) step = std::max(step, static_cast<long>(waiting.front().arrival_step));
      continue;
    }
    account_peak();
    if (log) {
      StepSnapshot snap;
      snap.step = step;
      snap.waiting = static_cast<int>(waiting.size());
      snap.free_blocks = bm_ ? bm_->stats().free_blocks : -1;
      snap.cached_blocks = bm_ ? bm_->stats().cached_blocks : -1;
      for (const Seq& s : running) {
        SeqSnapshot ss{s.req_idx, s.kv_len, s.done, {}};
        if (s.paged) ss.blocks = s.paged->block_table();
        snap.running.push_back(std::move(ss));
      }
      log->push_back(std::move(snap));
    }
    // 一步：每个运行中序列 decode 一次
    for (size_t i = 0; i < running.size(); ++i) {
      Seq& s = running[i];
      if (s.done) {
        ++m.idle_slot_steps;
        continue;
      }
      if (!StepDecode(s)) {
        // 抢占到达最晚的其他序列（保护已抢占 3 次者），重算恢复
        int victim = -1;
        for (int j = static_cast<int>(running.size()) - 1; j >= 0; --j) {
          if (j != static_cast<int>(i) && !running[j].done &&
              running[j].preempt_count < 3) {
            victim = j;
            break;
          }
        }
        if (victim < 0) {  // 无人可抢：自己回等待队列
          FreeSeq(s);
          ++s.preempt_count;
          ++m.preemptions;
          waiting.insert(waiting.begin(), std::move(s));
          running.erase(running.begin() + i);
          --i;
          continue;
        }
        Seq v = std::move(running[victim]);
        FreeSeq(v);
        ++v.preempt_count;
        ++m.preemptions;
        waiting.insert(waiting.begin(), std::move(v));
        running.erase(running.begin() + victim);
        if (victim < static_cast<int>(i)) --i;
        --i;  // 本步重试当前序列
        continue;
      }
      ++m.total_generated_tokens;
      if (s.done) {
        ++m.completed_sequences;
        req_latency[s.req_idx] =
            std::max(req_latency[s.req_idx], step - s.arrival_step + 1);
        if (--req_remaining[s.req_idx] == 0) ++m.completed_requests;
        FreeSeq(s);
      }
    }
    ++step;
    if (cfg_.sched == SchedMode::kIteration) {
      running.erase(std::remove_if(running.begin(), running.end(),
                                   [](const Seq& s) { return s.done; }),
                    running.end());
    } else if (std::all_of(running.begin(), running.end(),
                           [](const Seq& s) { return s.done; })) {
      running.clear();
    }
  }
  m.total_steps = step;
  long lat_sum = 0;
  for (long l : req_latency) lat_sum += l;
  m.avg_latency_steps =
      requests.empty() ? 0 : static_cast<double>(lat_sum) / requests.size();
  m.wall_ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
  return m;
}

}  // namespace miniserve
