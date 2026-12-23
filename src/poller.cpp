#include "miniserve/poller.h"

#include <unistd.h>

#if defined(__linux__)
#include <sys/epoll.h>
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__NetBSD__) || \
    defined(__OpenBSD__)
#include <sys/event.h>
#include <sys/time.h>
#include <sys/types.h>
#else
#error "Poller supports Linux (epoll) and macOS/BSD (kqueue) only"
#endif

namespace miniserve {

Poller::Poller() {
#if defined(__linux__)
  impl_fd_ = epoll_create1(0);
#else
  impl_fd_ = kqueue();
#endif
}

Poller::~Poller() {
  if (impl_fd_ >= 0) close(impl_fd_);
}

bool Poller::AddRead(int fd) {
#if defined(__linux__)
  epoll_event ev{};
  ev.events = EPOLLIN | EPOLLRDHUP;
  ev.data.fd = fd;
  return epoll_ctl(impl_fd_, EPOLL_CTL_ADD, fd, &ev) == 0;
#else
  struct kevent ev;
  EV_SET(&ev, static_cast<uintptr_t>(fd), EVFILT_READ, EV_ADD, 0, 0, nullptr);
  return kevent(impl_fd_, &ev, 1, nullptr, 0, nullptr) == 0;
#endif
}

void Poller::Remove(int fd) {
#if defined(__linux__)
  epoll_ctl(impl_fd_, EPOLL_CTL_DEL, fd, nullptr);
#else
  struct kevent ev;
  EV_SET(&ev, static_cast<uintptr_t>(fd), EVFILT_READ, EV_DELETE, 0, 0,
         nullptr);
  kevent(impl_fd_, &ev, 1, nullptr, 0, nullptr);
#endif
}

std::vector<PollEvent> Poller::Wait(int timeout_ms) {
  std::vector<PollEvent> out;
#if defined(__linux__)
  epoll_event events[64];
  int n = epoll_wait(impl_fd_, events, 64, timeout_ms);
  for (int i = 0; i < n; ++i) {
    out.push_back({events[i].data.fd,
                   static_cast<bool>(events[i].events & EPOLLIN),
                   static_cast<bool>(events[i].events &
                                     (EPOLLHUP | EPOLLRDHUP | EPOLLERR))});
  }
#else
  struct kevent events[64];
  struct timespec ts;
  struct timespec* tsp = nullptr;
  if (timeout_ms >= 0) {
    ts.tv_sec = timeout_ms / 1000;
    ts.tv_nsec = (timeout_ms % 1000) * 1000000L;
    tsp = &ts;
  }
  int n = kevent(impl_fd_, nullptr, 0, events, 64, tsp);
  for (int i = 0; i < n; ++i) {
    out.push_back({static_cast<int>(events[i].ident),
                   events[i].filter == EVFILT_READ,
                   static_cast<bool>(events[i].flags & EV_EOF)});
  }
#endif
  return out;
}

}  // namespace miniserve
