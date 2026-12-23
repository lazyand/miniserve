#include <cassert>
#include <cstdio>
#include <vector>

#include "miniserve/block_manager.h"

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

static BlockManager Make(int num_blocks = 8, int block_tokens = 4) {
  BlockManagerConfig cfg;
  cfg.num_blocks = num_blocks;
  cfg.block_tokens = block_tokens;
  cfg.num_layers = 2;
  cfg.num_heads = 2;
  cfg.head_dim = 8;
  auto r = BlockManager::Create(cfg);
  assert(r.ok());
  return std::move(*r.value);
}

int main() {
  // 配置校验
  {
    BlockManagerConfig bad;
    bad.block_tokens = 3;
    CHECK(!BlockManager::Create(bad).ok());
    bad.block_tokens = 16;
    bad.num_blocks = 0;
    CHECK(!BlockManager::Create(bad).ok());
  }
  // 分配/释放/耗尽/坏输入状态不变
  {
    auto bm = Make(2);
    auto a = bm.Allocate();
    auto b = bm.Allocate();
    CHECK(a.ok() && b.ok() && *a.value != *b.value);
    CHECK(!bm.Allocate().ok());  // 耗尽
    CHECK(bm.stats().free_blocks == 0);
    CHECK(!bm.Release(99).ok());
    CHECK(bm.Release(*a.value).ok());
    CHECK(!bm.Release(*a.value).ok());  // 重复释放
    CHECK(bm.stats().free_blocks == 1);
    CHECK(bm.CheckInvariants());
  }
  // 前缀共享：相同前缀命中、同块不同前文不命中、半块拒绝、持久缓存
  {
    auto bm = Make();
    std::vector<uint8_t> blk = {1, 2, 3, 4};
    auto a = bm.Allocate();
    auto reg = bm.RegisterPrefix(kRootHash, blk, *a.value);
    CHECK(reg.ok() && *reg.value == *a.value);
    CHECK(bm.in_index(*a.value));
    CHECK(bm.Release(*a.value).ok());  // 顺序到达：原请求已释放仍可命中
    CHECK(bm.stats().cached_blocks == 1);
    auto hit = bm.LookupPrefix(kRootHash, blk);
    CHECK(hit.ok() && hit.value->has_value() && **hit.value == *a.value);
    CHECK(bm.seq_refs(*a.value) == 1);
    auto miss = bm.LookupPrefix(12345, blk);  // 同块不同前文
    CHECK(miss.ok() && !miss.value->has_value());
    std::vector<uint8_t> half = {1, 2};
    CHECK(!bm.LookupPrefix(kRootHash, half).ok());
    CHECK(!bm.RegisterPrefix(kRootHash, half, *a.value).ok());
    CHECK(bm.stats().prefix_hits == 1 && bm.stats().prefix_misses == 1);
    CHECK(bm.CheckInvariants());
  }
  // 重复登记：先 retain 已有块，调用方换表后 release 临时块
  {
    auto bm = Make();
    std::vector<uint8_t> blk = {5, 6, 7, 8};
    auto a = bm.Allocate();
    CHECK(bm.RegisterPrefix(kRootHash, blk, *a.value).ok());
    auto tmp = bm.Allocate();
    auto reg = bm.RegisterPrefix(kRootHash, blk, *tmp.value);
    CHECK(reg.ok() && *reg.value == *a.value);
    CHECK(bm.seq_refs(*a.value) == 2);   // 原引用 + 新 retain
    CHECK(bm.Release(*tmp.value).ok());   // 调用方释放临时块
    CHECK(bm.CheckInvariants());
  }
  // LRU 淘汰纯缓存块；被引用的块不淘汰
  {
    auto bm = Make(2);
    std::vector<uint8_t> b1 = {1, 1, 1, 1}, b2 = {2, 2, 2, 2};
    auto a = bm.Allocate();
    CHECK(bm.RegisterPrefix(kRootHash, b1, *a.value).ok());
    CHECK(bm.Release(*a.value).ok());  // 纯缓存
    auto c = bm.Allocate();
    CHECK(bm.RegisterPrefix(kRootHash, b2, *c.value).ok());  // 仍被引用
    auto d = bm.Allocate();  // 池满，应淘汰 a 的缓存块
    CHECK(d.ok() && *d.value == *a.value);
    CHECK(bm.stats().prefix_evictions == 1);
    auto miss = bm.LookupPrefix(kRootHash, b1);
    CHECK(miss.ok() && !miss.value->has_value());
    CHECK(bm.CheckInvariants());
  }
  // COW：共享尾块复制、原块不变、独占不触发、无块时状态不变
  {
    auto bm = Make(2);
    auto a = bm.Allocate();
    bm.BlockView(*a.value, 0, true)[0] = 3.25f;
    CHECK(bm.Retain(*a.value).ok());  // 两分支共享
    auto cow = bm.CowIfShared(*a.value);
    CHECK(cow.ok() && *cow.value != *a.value);
    CHECK(bm.seq_refs(*a.value) == 1 && bm.seq_refs(*cow.value) == 1);
    CHECK(bm.BlockView(*cow.value, 0, true)[0] == 3.25f);
    bm.BlockView(*cow.value, 0, true)[0] = 9.0f;
    CHECK(bm.BlockView(*a.value, 0, true)[0] == 3.25f);  // 原块不变
    CHECK(bm.stats().cow_count == 1);
    auto same = bm.CowIfShared(*a.value);  // 独占不触发
    CHECK(same.ok() && *same.value == *a.value);
    CHECK(bm.stats().cow_count == 1);
    // 池满时 COW 失败且共享关系不变
    CHECK(bm.Retain(*a.value).ok());
    auto fail = bm.CowIfShared(*a.value);
    CHECK(!fail.ok());
    CHECK(bm.seq_refs(*a.value) == 2);
    CHECK(bm.CheckInvariants());
  }
  // 全部释放后无泄漏（缓存清空口径：未登记块回空闲）
  {
    auto bm = Make(4);
    std::vector<BlockId> ids;
    for (int i = 0; i < 4; ++i) ids.push_back(*bm.Allocate().value);
    for (BlockId id : ids) CHECK(bm.Release(id).ok());
    CHECK(bm.stats().free_blocks == 4);
    CHECK(bm.CheckInvariants());
  }
  std::printf("all %d checks passed\n", g_checks);
  return 0;
}
