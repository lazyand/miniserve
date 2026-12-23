# MiniServe

自研的 LLM 推理引擎最小内核（C++）：真实 Transformer 前向计算、
PagedAttention 式分页 KV Cache 管理（SOSP 2023）、Orca 式迭代级
连续批处理调度（OSDI 2022）、epoll/kqueue 网络服务层。机制对标
vLLM，规模极小：只支持自制字节词表架构与随机权重，复现的是机制
与趋势，不声称复现论文的 GPU 规模与吞吐数字。

## 为什么

静态批处理让短请求陪长请求空转；连续预留 KV 让大部分显存（内存）浪费在
没写到的位置上。MiniServe 把操作系统虚拟内存的那套搬进推理服务：
KV 切成固定大小的块，块表映射到不连续的物理块，共享前缀用引用计数，
分叉写时复制，内存不够时抢占并重算恢复。

## 组成

- **块管理器**：物理块池、引用计数、持久前缀缓存（父哈希键、只登记满块、
  LRU 淘汰）、写时复制、不变量自检。
- **Transformer 引擎**：Pre-norm、RMSNorm、RoPE、SwiGLU，字节级词表，
  随机权重；attention 真算，KV 真经块表读取。
- **调度器**：静态/迭代两种调度 × 连续/分页两种 KV 布局可切换，
  支持同 prompt 分叉、抢占重算恢复。
- **网络层**：单线程事件循环（Linux epoll / macOS kqueue 适配层），`POST /generate` 以 SSE 逐 token
  流式返回，客户端断开即取消并释放 KV 块，输出缓冲有界背压。
- **可视化**：调度器输出每步事件日志快照，生成单文件 HTML 回放页，
  每帧为该步完整真实状态，不插值。

正确性锚点：同一请求在连续与分页两种 KV 布局下 logits 一致；
前缀命中、分叉 COW 后与独立运行一致。规格合同见
[docs/SPEC.md](docs/SPEC.md)，架构见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 构建与测试

需要 Linux、C++20、CMake ≥ 3.20，无第三方依赖。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

## 运行服务

```bash
./build/miniserve 8080
curl -X POST localhost:8080/generate -H 'Content-Type: application/json' \
  -d '{"prompt_b64":"aGVsbG8=","max_new_tokens":32}'
```

## 基准

`./build/miniserve_bench` 跑四组消融（同一负载、同一模型）；
`./build/miniserve_viz docs/viz.html` 生成块池回放页。
首测数据与读法见 [docs/BENCH.md](docs/BENCH.md)，要点：

- 迭代调度：总步数 259→161，平均延迟 142→78 步，槽位空转 502→0。
- 分页 KV：预留浪费 84%→9.6%。
- 前缀共享：prefill 实际计算 token 减少约 40%。

CPU 小模型上 wall 时间的调度收益会被 prefill 批量化与测量噪声掩盖，
报告中如实注明，不照搬论文的 GPU 吞吐结论。

## 参考

- Yu et al., *Orca: A Distributed Serving System for Transformer-Based
  Generative Models*, OSDI 2022.
- Kwon et al., *Efficient Memory Management for Large Language Model
  Serving with PagedAttention*, SOSP 2023.

## 许可证

GPL-3.0 + NO CLAUDE 排除条款，见 [LICENSE](LICENSE)。因含排除条款，
这不是标准 GPL-3.0，GitHub 显示为 Other。
