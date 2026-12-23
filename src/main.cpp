#include <cstdio>
#include <cstdlib>

#include "miniserve/server.h"

int main(int argc, char** argv) {
  int port = argc > 1 ? std::atoi(argv[1]) : 8080;
  miniserve::ModelConfig mc;
  auto eng = miniserve::Engine::CreateRandom(mc, 20261223);
  if (!eng.ok()) return 1;
  miniserve::Server server(*eng.value);
  if (!server.Listen(port)) {
    std::fprintf(stderr, "listen failed on %d\n", port);
    return 1;
  }
  std::printf("miniserve listening on 127.0.0.1:%d\n", server.port());
  std::fflush(stdout);
  server.Run();
  return 0;
}
