#pragma once
#include <vector>

namespace miniserve {

// 事件多路复用适配层：Linux 用 epoll，macOS/BSD 用 kqueue，
// 上层只看到「哪个 fd 可读 / 已挂断」。
struct PollEvent {
  int fd;
  bool readable;
  bool hangup;
};

class Poller {
 public:
  Poller();
  ~Poller();
  Poller(const Poller&) = delete;
  Poller& operator=(const Poller&) = delete;

  bool AddRead(int fd);
  void Remove(int fd);
  // timeout_ms < 0 表示无限等待。返回本轮就绪事件。
  std::vector<PollEvent> Wait(int timeout_ms);

 private:
  int impl_fd_ = -1;  // epoll fd 或 kqueue fd
};

}  // namespace miniserve
