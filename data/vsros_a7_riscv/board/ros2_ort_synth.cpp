// vsros_sweep PREDECLARE A7 on the K3 legged stacks (legged_nav / legged_vla): "ROS 2 + best existing runtime",
// one process per node. Sibling of k3_synth board/up/ros/ros2_synth.cpp (same release semantics, trace format and
// RESULT line, so k3_synth analyze.py run_ros reads it unchanged); the job calls ONNX Runtime (vendor ORT
// 1.24.2+spacemit.a1; SpaceMIT EP with no options, or the CPU EP) on the selected build instead of the k3ir driver.
//
// Releases: all processes share T0 (CLOCK_MONOTONIC ns, --t0-ns). At T0 the wall timer is created (release k = T0 +
// k P), instance 0 runs inline, then the executor spins; each timer callback runs the next undelivered instance.
// The aperiodic node (--period-ms 0) runs once from T0. SCHED_OTHER, no affinity set, no AI-thread registration by
// the process (the EP registers its own workers).
//
// usage: ros2_ort_synth --node NAME --period-ms P --n-inst N --deadline-ms D --t0-ns T0 --trace FILE [--out DUMP]
//        -- run   <rt> <model.onnx> <input.bin>                        (one inference; input.bin = the inputs packed
//                                                                       in graph order, fp32, first record)
//        -- ddpm  <rt> <step.onnx> <win.bin> <sched.bin> <temb.bin>     (5-step DDPM action on window 0, k3ir ddpm_job)
//        -- chunk <rt> <vision> <prefix> <step> <obs.bin> <temb.bin>    (SmolVLA chunk on observation 0, k3ir chunk_job;
//                                                                       rt may be a per-graph list "ep,cpu,ep")
// Trace: node,inst,release_ns,start_ns,end_ns,cpu (CLOCK_MONOTONIC).
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <dirent.h>
#include <errno.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>
#include "rclcpp/rclcpp.hpp"
#include "onnxruntime_cxx_api.h"
#include "spacemit_ort_env_c_api.h"

static inline int64_t mono_ns() { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec; }
template <class T> static std::vector<T> readv(const std::string &p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate); std::vector<T> v; if (!f) return v;
  size_t n = (size_t)f.tellg(); f.seekg(0); v.resize(n / sizeof(T)); f.read((char *)v.data(), n); return v;
}
static std::string proc_field(const std::string &path, const char *key) {
  FILE *f = fopen(path.c_str(), "r"); char line[512]; std::string v = "?"; if (!f) return v; size_t kl = strlen(key);
  while (fgets(line, sizeof line, f)) if (!strncmp(line, key, kl)) { v = line + kl; while (!v.empty() && (v.back() == '\n' || v.back() == ' ' || v.back() == '\t')) v.pop_back();
    size_t i = v.find_first_not_of(" \t"); v = i == std::string::npos ? "" : v.substr(i); break; }
  fclose(f); return v;
}

struct G {   // one ORT session with its I/O description
  std::unique_ptr<Ort::Session> s; std::vector<std::string> in_s, out_s; std::vector<const char *> in, out;
  std::vector<std::vector<int64_t>> ishape; std::vector<size_t> isz;
};
static Ort::Env *g_env;
static std::string g_rt;
static Ort::MemoryInfo g_mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
static void load(G &g, const std::string &path, int gi = 0) {
  Ort::SessionOptions so;
  // rt per graph: "ep" | "cpu", or a comma list for the chunk's three graphs (e.g. "ep,cpu,ep")
  std::string rt = g_rt; { size_t b = 0; for (int i = 0; i < gi && b != std::string::npos; i++) b = g_rt.find(',', b) == std::string::npos ? std::string::npos : g_rt.find(',', b) + 1;
    if (b != std::string::npos) rt = g_rt.substr(b, g_rt.find(',', b) - b); }
  if (rt == "ep") {
    OrtStatus *st = OrtSessionOptionsSpaceMITEnvInit(so, nullptr, nullptr, 0);
    if (st) { fprintf(stderr, "ep_init: %s\n", Ort::GetApi().GetErrorMessage(st)); Ort::GetApi().ReleaseStatus(st); }
  }
  g.s.reset(new Ort::Session(*g_env, path.c_str(), so));
  Ort::AllocatorWithDefaultOptions al;
  for (size_t i = 0; i < g.s->GetInputCount(); i++) {
    g.in_s.push_back(g.s->GetInputNameAllocated(i, al).get());
    auto sh = g.s->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape(); size_t n = 1; for (auto d : sh) n *= d;
    g.ishape.push_back(sh); g.isz.push_back(n);
  }
  for (size_t i = 0; i < g.s->GetOutputCount(); i++) g.out_s.push_back(g.s->GetOutputNameAllocated(i, al).get());
  for (auto &x : g.in_s) g.in.push_back(x.c_str());
  for (auto &x : g.out_s) g.out.push_back(x.c_str());
}
static std::vector<Ort::Value> run(G &g, const std::vector<float *> &ptrs) {
  std::vector<Ort::Value> xs;
  for (size_t i = 0; i < ptrs.size(); i++)
    xs.push_back(Ort::Value::CreateTensor<float>(g_mi, ptrs[i], g.isz[i], g.ishape[i].data(), g.ishape[i].size()));
  return g.s->Run(Ort::RunOptions{nullptr}, g.in.data(), xs.data(), xs.size(), g.out.data(), g.out.size());
}

// job state
static std::string g_kind;
static G g1, g2, g3;
static std::vector<float> g_in, g_win, g_temb, g_obs, g_x, g_dump;
static std::vector<double> g_sch;
static void job() {
  if (g_kind == "run") {
    std::vector<float *> p; size_t off = 0;
    for (size_t i = 0; i < g1.isz.size(); i++) { p.push_back(g_in.data() + off); off += g1.isz[i]; }
    auto o = run(g1, p);
    g_dump.clear();
    for (auto &v : o) { const float *d = v.GetTensorData<float>(); g_dump.insert(g_dump.end(), d, d + v.GetTensorTypeAndShapeInfo().GetElementCount()); }
  } else if (g_kind == "ddpm") {
    const size_t nc = 360, n = 192, ne = 256; const int steps = 5;
    std::vector<float> cond(g_win.begin(), g_win.begin() + nc), te(ne);
    g_x.assign(g_win.begin() + nc, g_win.begin() + nc + n);
    for (int s = 0; s < steps; s++) {
      const double *cc = g_sch.data() + s * 6;
      std::copy(g_temb.begin() + (size_t)cc[0] * ne, g_temb.begin() + (size_t)cc[0] * ne + ne, te.begin());
      auto o = run(g1, {g_x.data(), te.data(), cond.data()});
      const float *eps = o[0].GetTensorData<float>(), *nz = g_win.data() + nc + n + (size_t)s * n;
      for (size_t i = 0; i < n; i++) {
        float x0 = (g_x[i] - (float)cc[1] * eps[i]) / (float)cc[2];
        x0 = x0 < -1.0f ? -1.0f : (x0 > 1.0f ? 1.0f : x0);
        float m = (float)cc[3] * x0 + (float)cc[4] * g_x[i];
        if (cc[5] > 0) m = m + (float)cc[5] * nz[i];
        g_x[i] = m;
      }
    }
    g_dump = g_x;
  } else {   // chunk
    float *pix = g_obs.data(), *lang = pix + g1.isz[0], *state = lang + g2.isz[1], *noise = state + g2.isz[2];
    auto vo = run(g1, {pix});
    auto po = run(g2, {vo[0].GetTensorMutableData<float>(), lang, state});
    g_x.assign(noise, noise + g3.isz[1]);
    const float dt = -1.0f / 5;
    for (int s = 0; s < 5; s++) {
      auto so = run(g3, {po[0].GetTensorMutableData<float>(), g_x.data(), g_temb.data() + (size_t)s * g3.isz[2]});
      const float *v = so[0].GetTensorData<float>();
      for (size_t i = 0; i < g_x.size(); i++) g_x[i] = g_x[i] + dt * v[i];
    }
    g_dump = g_x;
  }
}

int main(int argc, char **argv) {
  std::string name, trace, dump; double P = 0, D = 0; int N = 1; int64_t T0 = 0; int k = -1;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto nx = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
    if (a == "--") { k = i + 1; break; }
    else if (a == "--node") name = nx(); else if (a == "--period-ms") P = atof(nx().c_str());
    else if (a == "--n-inst") N = atoi(nx().c_str()); else if (a == "--deadline-ms") D = atof(nx().c_str());
    else if (a == "--t0-ns") T0 = strtoll(nx().c_str(), nullptr, 10); else if (a == "--trace") trace = nx();
    else if (a == "--out") dump = nx();
    else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  if (k < 0 || k + 2 >= argc || name.empty() || !T0) { fprintf(stderr, "usage: see source\n"); return 2; }
  setvbuf(stdout, nullptr, _IOLBF, 0);
  g_kind = argv[k]; g_rt = argv[k + 1];
  int rargc = 1; char *rargv[] = {argv[0], nullptr};
  rclcpp::init(rargc, rargv);
  rclcpp::NodeOptions opts; opts.start_parameter_services(false); opts.start_parameter_event_publisher(false); opts.enable_rosout(false);
  auto node = std::make_shared<rclcpp::Node>(name, opts);
  auto exec = std::make_shared<rclcpp::executors::SingleThreadedExecutor>(); exec->add_node(node);
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "a7synth"); g_env = &env;
  try {
    if (g_kind == "run") { load(g1, argv[k + 2]); g_in = readv<float>(argv[k + 3]); }
    else if (g_kind == "ddpm") { load(g1, argv[k + 2]); g_win = readv<float>(argv[k + 3]); g_sch = readv<double>(argv[k + 4]); g_temb = readv<float>(argv[k + 5]); }
    else { load(g1, argv[k + 2], 0); load(g2, argv[k + 3], 1); load(g3, argv[k + 4], 2); g_obs = readv<float>(argv[k + 5]); g_temb = readv<float>(argv[k + 6]); }
    job(); job();   // two warm-up jobs (as the k3ir arms' --warm 2)
    printf("READY node=%s\n", name.c_str()); fflush(stdout);
  } catch (const std::exception &e) { fprintf(stderr, "setup: %s\n", e.what()); return 4; }
  std::vector<int64_t> rel(N, 0), st(N, 0), en(N, 0); std::vector<int> cpu(N, -1);
  std::string obs_pre = "threads=" + proc_field("/proc/self/status", "Threads:") + " proc_cpus_allowed=" + proc_field("/proc/self/status", "Cpus_allowed_list:");
  const int64_t slack = T0 - mono_ns();
  if (slack > 0) { struct timespec ts = {(time_t)(T0 / 1000000000LL), (long)(T0 % 1000000000LL)};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {} }
  const int64_t Pn = (int64_t)(P * 1e6);
  std::string err;
  auto one = [&](int i) { rel[i] = T0 + (int64_t)i * Pn; st[i] = mono_ns(); cpu[i] = sched_getcpu();
    try { job(); } catch (const std::exception &e) { if (err.empty()) err = e.what(); }
    en[i] = mono_ns(); };
  if (P <= 0) one(0);
  else {
    std::atomic<int> next{1}; rclcpp::TimerBase::SharedPtr timer;
    timer = node->create_wall_timer(std::chrono::nanoseconds(Pn), [&]() {
      int i = next.load(); if (i >= N) { timer->cancel(); exec->cancel(); return; }
      one(i); next.store(i + 1); if (i + 1 >= N) { timer->cancel(); exec->cancel(); } });
    one(0);
    if (N > 1) exec->spin();
  }
  int miss = 0, ran = 0;
  for (int i = 0; i < N; i++) if (en[i]) { ran++; if (P > 0 && en[i] - rel[i] > (int64_t)(D * 1e6)) miss++; }
  printf("RESULT ros2 node=%s rc=0 n_inst=%d ran=%d misses=%d ready_slack_ms=%.1f rmw=%s rt=%s err=%s\n", name.c_str(), N, ran, miss,
         slack / 1e6, getenv("RMW_IMPLEMENTATION") ? getenv("RMW_IMPLEMENTATION") : "(default)", g_rt.c_str(), err.empty() ? "-" : err.c_str());
  printf("OBSERVED node=%s at_ready: %s\n", name.c_str(), obs_pre.c_str());
  { std::string m; DIR *d = opendir("/proc/self/task");
    if (d) { struct dirent *e; while ((e = readdir(d))) { if (e->d_name[0] == '.') continue;
        m += proc_field(std::string("/proc/self/task/") + e->d_name + "/status", "Cpus_allowed_list:") + ";"; } closedir(d); }
    printf("OBSERVED node=%s at_end: threads=%s task_masks=%s\n", name.c_str(), proc_field("/proc/self/status", "Threads:").c_str(), m.c_str()); }
  if (!trace.empty()) { FILE *f = fopen(trace.c_str(), "w");
    if (f) { fprintf(f, "node,inst,release_ns,start_ns,end_ns,cpu\n");
      for (int i = 0; i < N; i++) fprintf(f, "%s,%d,%lld,%lld,%lld,%d\n", name.c_str(), i, (long long)rel[i], (long long)st[i], (long long)en[i], cpu[i]);
      fclose(f); } }
  if (!dump.empty()) { FILE *f = fopen(dump.c_str(), "wb"); if (f) { fwrite(g_dump.data(), 4, g_dump.size(), f); fclose(f); } }
  fflush(stdout); fflush(stderr);
  _exit(ran == N && err.empty() ? 0 : 3);
}
