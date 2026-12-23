#pragma once
#include <atomic>
#include <cstdint>

#include "miniserve/sequence.h"

namespace miniserve {

// 网络层（Linux epoll / macOS kqueue，经 Poller 适配）：POST /generate（JSON: prompt_b64, max_new_tokens）SSE 流式
// 返回 token 事件；GET /health。单线程事件循环与 decode 步交错，
// 客户端断开即取消并释放块；输出缓冲有界，慢客户端触发背压暂停生成。
class Server {
 public:
  Server(const Engine& engine, int num_blocks = 512, int block_tokens = 16);
  ~Server();
  bool Listen(int port);   // port=0 随机端口
  int port() const { return port_; }
  void Run();              // 阻塞直到 Stop()
  void Stop() { stop_.store(true); }
  int completed_requests() const { return completed_.load(); }
  int cancelled_requests() const { return cancelled_.load(); }

 private:
  const Engine& engine_;
  BlockManager bm_;
  int listen_fd_ = -1;
  int port_ = 0;
  std::atomic<bool> stop_{false};
  std::atomic<int> completed_{0};
  std::atomic<int> cancelled_{0};
};

}  // namespace miniserve
