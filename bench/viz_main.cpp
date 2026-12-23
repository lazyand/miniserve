#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "miniserve/scheduler.h"

using namespace miniserve;

// 跑一遍真实负载，把每步快照（事件日志）嵌进单文件 HTML 回放页。
// 每帧是该步的完整真实状态，不插值。
int main(int argc, char** argv) {
  std::string out_path = argc > 1 ? argv[1] : "viz.html";
  ModelConfig mc;
  mc.d_model = 128;
  mc.num_layers = 2;
  mc.num_heads = 4;
  mc.max_positions = 512;
  auto eng = Engine::CreateRandom(mc, 99);
  if (!eng.ok()) return 1;

  std::mt19937 rng(20261223);
  std::vector<uint8_t> shared(64);
  for (auto& b : shared) b = 'a' + rng() % 26;
  std::vector<Request> reqs;
  for (int i = 0; i < 24; ++i) {
    Request r;
    if (i % 2 == 0) r.prompt = shared;
    int extra = 16 + rng() % 64;
    for (int j = 0; j < extra; ++j) r.prompt.push_back('a' + rng() % 26);
    r.max_new_tokens = 16 + rng() % 48;
    r.arrival_step = i * 2;
    reqs.push_back(r);
  }
  Request fork_req;
  fork_req.prompt.assign(shared.begin(), shared.begin() + 50);
  fork_req.max_new_tokens = 24;
  fork_req.arrival_step = 10;
  fork_req.branches = 4;
  reqs.push_back(fork_req);

  SchedulerConfig cfg;
  cfg.sched = SchedMode::kIteration;
  cfg.kv = KvMode::kPaged;
  cfg.prefix_sharing = true;
  cfg.max_running = 8;
  cfg.num_blocks = 128;
  cfg.block_tokens = 16;
  EventLog log;
  Metrics m = Scheduler(*eng.value, cfg).Run(reqs, &log);

  std::ofstream out(out_path);
  out << "<!DOCTYPE html><html lang=\"zh\"><head><meta charset=\"utf-8\">"
         "<title>MiniServe KV 块池回放</title><style>"
         "body{font-family:system-ui,sans-serif;margin:24px;background:#f8fafc;color:#0f172a}"
         "canvas{background:#fff;border:1px solid #e2e8f0;border-radius:12px}"
         "button,input{font-size:15px} .row{display:flex;gap:12px;align-items:center;margin:12px 0}"
         "</style></head><body>"
         "<h2>MiniServe KV 块池回放</h2>"
         "<p>迭代调度 + 分页 KV + 前缀共享，真实运行的每步快照（不插值）。"
         "每格一个物理块，颜色=所属请求，灰=空闲，浅蓝=前缀缓存。</p>"
         "<div class=\"row\"><button id=\"play\">播放</button>"
         "<input id=\"scrub\" type=\"range\" min=\"0\" value=\"0\" style=\"flex:1\">"
         "<span id=\"info\"></span></div>"
         "<canvas id=\"cv\" width=\"960\" height=\"480\"></canvas>"
         "<script>const LOG=[";
  for (size_t i = 0; i < log.size(); ++i) {
    const auto& s = log[i];
    out << (i ? "," : "") << "{\"step\":" << s.step
        << ",\"waiting\":" << s.waiting << ",\"free\":" << s.free_blocks
        << ",\"cached\":" << s.cached_blocks << ",\"seqs\":[";
    for (size_t j = 0; j < s.running.size(); ++j) {
      const auto& q = s.running[j];
      out << (j ? "," : "") << "{\"req\":" << q.req_idx
          << ",\"kv\":" << q.kv_len << ",\"done\":" << (q.done ? 1 : 0)
          << ",\"blocks\":[";
      for (size_t k = 0; k < q.blocks.size(); ++k) {
        out << (k ? "," : "") << q.blocks[k];
      }
      out << "]}";
    }
    out << "]}";
  }
  out << "];const NUM_BLOCKS=" << cfg.num_blocks << ";"
      << "const COLORS=['#2563eb','#dc2626','#16a34a','#9333ea','#ea580c',"
         "'#0891b2','#db2777','#65a30d','#7c3aed','#b45309','#0f766e','#be123c'];"
         "const cv=document.getElementById('cv'),ctx=cv.getContext('2d');"
         "const scrub=document.getElementById('scrub'),info=document.getElementById('info');"
         "scrub.max=LOG.length-1;let frame=0,timer=null;"
         "function draw(){const s=LOG[frame];ctx.clearRect(0,0,960,480);"
         "const owner=new Map(),shared=new Set();"
         "for(const q of s.seqs)for(const b of q.blocks){"
         "if(owner.has(b)&&owner.get(b)!==q.req)shared.add(b);owner.set(b,q.req);}"
         "const cols=32,cell=28,gap=2;"
         "for(let b=0;b<NUM_BLOCKS;b++){const x=10+(b%cols)*(cell+gap),"
         "y=10+Math.floor(b/cols)*(cell+gap);"
         "ctx.fillStyle=owner.has(b)?COLORS[owner.get(b)%COLORS.length]:'#e5e7eb';"
         "ctx.beginPath();ctx.roundRect(x,y,cell,cell,5);ctx.fill();"
         "if(shared.has(b)){ctx.strokeStyle='#0f172a';ctx.lineWidth=2.5;"
         "ctx.beginPath();ctx.roundRect(x+1.5,y+1.5,cell-3,cell-3,4);ctx.stroke();}}"
         "ctx.fillStyle='#0f172a';ctx.font='15px system-ui';let ty=150;"
         "for(const q of s.seqs){ctx.fillStyle=COLORS[q.req%COLORS.length];"
         "ctx.fillRect(10,ty-11,14,14);ctx.fillStyle='#0f172a';"
         "ctx.fillText('请求 '+q.req+'  kv_len='+q.kv+'  块数='+q.blocks.length+"
         "(q.done?'  已完成（槽位空转）':''),32,ty);ty+=24;}"
         "info.textContent='步 '+s.step+' / '+(LOG.length-1)+'  运行 '+s.seqs.length+"
         "'  等待 '+s.waiting+'  空闲块 '+s.free+'  缓存块 '+s.cached;"
         "scrub.value=frame;}"
         "scrub.oninput=()=>{frame=+scrub.value;draw();};"
         "document.getElementById('play').onclick=e=>{"
         "if(timer){clearInterval(timer);timer=null;e.target.textContent='播放';}"
         "else{e.target.textContent='暂停';timer=setInterval(()=>{"
         "frame=(frame+1)%LOG.length;draw();},120);}};"
         "draw();</script></body></html>\n";
  std::printf("wrote %s: %zu frames, steps=%ld tokens=%ld wall=%.0fms\n",
              out_path.c_str(), log.size(), m.total_steps,
              m.total_generated_tokens, m.wall_ms);
  return 0;
}
