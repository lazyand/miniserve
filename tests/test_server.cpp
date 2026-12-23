#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <string>
#include <thread>

#include "miniserve/server.h"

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

static std::string HttpRequest(int port, const std::string& req) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) return "";
  send(fd, req.data(), req.size(), 0);
  std::string resp;
  char buf[4096];
  ssize_t r;
  while ((r = recv(fd, buf, sizeof(buf), 0)) > 0) resp.append(buf, r);
  close(fd);
  return resp;
}

static int CountOccurrences(const std::string& s, const std::string& pat) {
  int n = 0;
  for (size_t p = 0; (p = s.find(pat, p)) != std::string::npos; ++p) ++n;
  return n;
}

int main() {
  ModelConfig mc;
  mc.d_model = 64;
  mc.num_layers = 2;
  mc.num_heads = 4;
  mc.max_positions = 256;
  auto eng = Engine::CreateRandom(mc, 11);
  CHECK(eng.ok());
  Server server(*eng.value, 128, 8);
  CHECK(server.Listen(0));
  std::thread th([&] { server.Run(); });

  std::string health = HttpRequest(
      server.port(), "GET /health HTTP/1.1\r\nHost: x\r\n\r\n");
  CHECK(health.find("200 OK") != std::string::npos);
  CHECK(health.find("ok") != std::string::npos);

  // "hello world" base64 = aGVsbG8gd29ybGQ=
  std::string body = "{\"prompt_b64\": \"aGVsbG8gd29ybGQ=\", \"max_new_tokens\": 16}";
  std::string req = "POST /generate HTTP/1.1\r\nHost: x\r\nContent-Type: "
                    "application/json\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\n\r\n" + body;
  std::string resp = HttpRequest(server.port(), req);
  CHECK(resp.find("text/event-stream") != std::string::npos);
  CHECK(CountOccurrences(resp, "\"token\"") == 16);
  CHECK(resp.find("\"done\": true") != std::string::npos);

  // 并发三请求
  std::string resps[3];
  std::thread clients[3];
  for (int i = 0; i < 3; ++i) {
    clients[i] = std::thread([&, i] { resps[i] = HttpRequest(server.port(), req); });
  }
  for (auto& t : clients) t.join();
  for (auto& r : resps) CHECK(CountOccurrences(r, "\"token\"") == 16);

  // 坏请求 400 / 未知路径 404
  std::string bad_body = "{\"prompt_b64\": \"\", \"max_new_tokens\": 4}";
  std::string bad = HttpRequest(
      server.port(),
      "POST /generate HTTP/1.1\r\nHost: x\r\nContent-Length: " +
          std::to_string(bad_body.size()) + "\r\n\r\n" + bad_body);
  CHECK(bad.find("400") != std::string::npos);
  std::string nf = HttpRequest(server.port(), "GET /nope HTTP/1.1\r\nHost: x\r\n\r\n");
  CHECK(nf.find("404") != std::string::npos);

  // 中途断开取消：发长生成后立即关闭，服务器应记取消且不崩
  std::string long_body =
      "{\"prompt_b64\": \"aGVsbG8gd29ybGQ=\", \"max_new_tokens\": 200}";
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(server.port());
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  CHECK(connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
  std::string long_req = "POST /generate HTTP/1.1\r\nHost: x\r\nContent-Length: " +
                         std::to_string(long_body.size()) + "\r\n\r\n" + long_body;
  send(fd, long_req.data(), long_req.size(), 0);
  char buf[256];
  recv(fd, buf, sizeof(buf), 0);
  close(fd);
  for (int i = 0; i < 50 && server.cancelled_requests() == 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  CHECK(server.cancelled_requests() >= 1);
  CHECK(server.completed_requests() == 4);

  server.Stop();
  th.join();
  std::printf("all %d checks passed\n", g_checks);
  return 0;
}
