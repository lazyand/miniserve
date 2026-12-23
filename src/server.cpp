#include "miniserve/server.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <string>

namespace miniserve {
namespace {

bool SetNonBlocking(int fd) {
  int flags = fcntl(fd, F_GETFL, 0);
  return flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

std::vector<uint8_t> Base64Decode(const std::string& s) {
  static const std::string tbl =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::vector<uint8_t> out;
  int val = 0, bits = -8;
  for (char c : s) {
    if (c == '=') break;
    size_t p = tbl.find(c);
    if (p == std::string::npos) continue;
    val = (val << 6) | static_cast<int>(p);
    bits += 6;
    if (bits >= 0) {
      out.push_back(static_cast<uint8_t>((val >> bits) & 0xff));
      bits -= 8;
    }
  }
  return out;
}

std::string JsonString(const std::string& body, const std::string& key) {
  std::string pat = "\"" + key + "\"";
  size_t p = body.find(pat);
  if (p == std::string::npos) return "";
  p = body.find('"', body.find(':', p) + 1);
  if (p == std::string::npos) return "";
  size_t e = body.find('"', p + 1);
  return e == std::string::npos ? "" : body.substr(p + 1, e - p - 1);
}
int JsonInt(const std::string& body, const std::string& key, int dflt) {
  std::string pat = "\"" + key + "\"";
  size_t p = body.find(pat);
  if (p == std::string::npos) return dflt;
  p = body.find(':', p);
  if (p == std::string::npos) return dflt;
  return std::atoi(body.c_str() + p + 1);
}

struct Conn {
  int fd = -1;
  std::string in;
  std::string out;
  bool headers_sent = false;
  bool generating = false;
  bool done = false;
  std::unique_ptr<PagedSequence> seq;
  uint8_t pending = 0;
  int generated = 0;
  int max_new = 0;
};

constexpr size_t kMaxOutBuffer = 64 * 1024;  // 背压上限

}  // namespace

Server::Server(const Engine& engine, int num_blocks, int block_tokens)
    : engine_(engine),
      bm_(std::move(*BlockManager::Create([&] {
        BlockManagerConfig bc;
        bc.num_blocks = num_blocks;
        bc.block_tokens = block_tokens;
        bc.num_layers = engine.config().num_layers;
        bc.num_heads = engine.config().num_heads;
        bc.head_dim = engine.config().head_dim();
        return bc;
      }())
                        .value)) {}

Server::~Server() {
  if (listen_fd_ >= 0) close(listen_fd_);
}

bool Server::Listen(int port) {
  listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) return false;
  int one = 1;
  setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
      listen(listen_fd_, 64) < 0 || !SetNonBlocking(listen_fd_)) {
    return false;
  }
  socklen_t len = sizeof(addr);
  getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len);
  port_ = ntohs(addr.sin_port);
  return true;
}

void Server::Run() {
  int ep = epoll_create1(0);
  epoll_event ev{};
  ev.events = EPOLLIN;
  ev.data.fd = listen_fd_;
  epoll_ctl(ep, EPOLL_CTL_ADD, listen_fd_, &ev);
  std::map<int, std::unique_ptr<Conn>> conns;

  auto close_conn = [&](int fd, bool cancelled) {
    auto it = conns.find(fd);
    if (it == conns.end()) return;
    if (cancelled && it->second->generating && !it->second->done) {
      ++cancelled_;
    }
    epoll_ctl(ep, EPOLL_CTL_DEL, fd, nullptr);
    close(fd);
    conns.erase(it);  // seq 析构释放块
  };

  while (!stop_.load()) {
    bool any_generating = false;
    for (auto& [fd, c] : conns) any_generating |= c->generating && !c->done;
    epoll_event events[64];
    int n = epoll_wait(ep, events, 64, any_generating ? 0 : 100);
    for (int i = 0; i < n; ++i) {
      int fd = events[i].data.fd;
      if (fd == listen_fd_) {
        while (true) {
          int cfd = accept(listen_fd_, nullptr, nullptr);
          if (cfd < 0) break;
          SetNonBlocking(cfd);
          auto conn = std::make_unique<Conn>();
          conn->fd = cfd;
          conns[cfd] = std::move(conn);
          epoll_event cev{};
          cev.events = EPOLLIN | EPOLLRDHUP;
          cev.data.fd = cfd;
          epoll_ctl(ep, EPOLL_CTL_ADD, cfd, &cev);
        }
        continue;
      }
      auto it = conns.find(fd);
      if (it == conns.end()) continue;
      Conn& c = *it->second;
      if (events[i].events & (EPOLLHUP | EPOLLRDHUP | EPOLLERR)) {
        // 先把可读数据读完再判定断开
        char buf[8192];
        ssize_t r = recv(fd, buf, sizeof(buf), 0);
        if (r <= 0) {
          close_conn(fd, true);
          continue;
        }
        c.in.append(buf, r);
      } else if (events[i].events & EPOLLIN) {
        char buf[8192];
        ssize_t r = recv(fd, buf, sizeof(buf), 0);
        if (r <= 0) {
          close_conn(fd, true);
          continue;
        }
        c.in.append(buf, r);
      }
      // 请求完整性：headers + Content-Length
      size_t hdr_end = c.in.find("\r\n\r\n");
      if (hdr_end == std::string::npos || c.generating || c.done) continue;
      std::string head = c.in.substr(0, hdr_end);
      if (head.rfind("GET /health", 0) == 0) {
        c.out += "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
                 "Content-Length: 2\r\nConnection: close\r\n\r\nok";
        c.done = true;
        continue;
      }
      if (head.rfind("POST /generate", 0) != 0) {
        c.out += "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n"
                 "Connection: close\r\n\r\n";
        c.done = true;
        continue;
      }
      int content_len = 0;
      size_t cl = head.find("Content-Length:");
      if (cl != std::string::npos) content_len = std::atoi(head.c_str() + cl + 15);
      if (static_cast<int>(c.in.size() - hdr_end - 4) < content_len) continue;
      std::string body = c.in.substr(hdr_end + 4, content_len);
      auto prompt = Base64Decode(JsonString(body, "prompt_b64"));
      c.max_new = std::clamp(JsonInt(body, "max_new_tokens", 32), 1, 248);
      if (prompt.empty() ||
          static_cast<int>(prompt.size()) + c.max_new >
              engine_.config().max_positions) {
        c.out += "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n"
                 "Connection: close\r\n\r\n";
        c.done = true;
        continue;
      }
      c.seq = std::make_unique<PagedSequence>(bm_, engine_.config());
      auto logits = c.seq->Prefill(engine_, prompt);
      if (!logits.ok()) {
        c.out += "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n"
                 "Connection: close\r\n\r\n";
        c.done = true;
        c.seq.reset();
        continue;
      }
      c.pending = static_cast<uint8_t>(
          std::max_element(logits.value->begin(), logits.value->end()) -
          logits.value->begin());
      c.generating = true;
      c.out += "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
               "Cache-Control: no-cache\r\nConnection: close\r\n\r\n";
      c.headers_sent = true;
    }

    // decode 步：每连接一步，输出缓冲满则背压暂停
    std::vector<int> to_close;
    for (auto& [fd, cp] : conns) {
      Conn& c = *cp;
      if (c.generating && !c.done && c.out.size() < kMaxOutBuffer) {
        char event[64];
        int len = std::snprintf(event, sizeof(event),
                                "data: {\"token\": %d}\n\n", c.pending);
        c.out.append(event, len);
        ++c.generated;
        if (c.generated >= c.max_new) {
          c.out += "data: {\"done\": true}\n\n";
          c.done = true;
          ++completed_;
          c.seq.reset();
        } else {
          auto logits = c.seq->AppendToken(engine_, c.pending);
          if (!logits.ok()) {
            c.out += "data: {\"error\": \"out_of_blocks\"}\n\n";
            c.done = true;
            c.seq.reset();
          } else {
            c.pending = static_cast<uint8_t>(
                std::max_element(logits.value->begin(), logits.value->end()) -
                logits.value->begin());
          }
        }
      }
      // 刷出输出
      while (!c.out.empty()) {
        ssize_t sent = send(fd, c.out.data(), c.out.size(), MSG_NOSIGNAL);
        if (sent > 0) {
          c.out.erase(0, sent);
        } else if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
          break;
        } else {
          to_close.push_back(fd);
          break;
        }
      }
      if (c.done && c.out.empty()) to_close.push_back(fd);
    }
    for (int fd : to_close) close_conn(fd, false);
  }
  for (auto& [fd, c] : conns) close(fd);
  close(ep);
}

}  // namespace miniserve
