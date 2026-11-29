// vsros_sweep PREDECLARE A7: "ROS 2 + best existing runtime" on the SpacemiT K3 / K1.
//
// Sibling of k3/board/ros2_fam_k3.cpp (same release semantics, same trace format, so analyze.py reads it unchanged):
//   * one process; one rclcpp::Node + its own SingleThreadedExecutor on its own OS thread per network;
//     SCHED_OTHER, no affinity set by the node, no AI-thread registration by the node (A7 placement);
//   * the timer callback calls the selected runtime's inference API (ONNX Runtime C++ API, Ort::Session::Run) on the
//     network's selected build (ONNX file), instead of k3rt_net_run;
//   * runtime: "cpu" = ORT CPU EP (MLAS), session options untouched (intra_op_num_threads unset = ORT default);
//     "ep" = SpaceMIT EP with no provider options; "ep_vendor" = SpaceMIT EP with SpacemiT's published config
//     (K3: INTRA_THREAD_NUM 8, INTER_THREAD_NUM 1, INTRA_THREAD_AFFINITY 8..15; K1: 4, 1, 0..3);
//     one Ort::Env per process, one session per node (ORT default: per-session thread pools);
//   * start barrier: every thread builds its node + session and runs one warm-up inference, then all wait for t0;
//   * periodic network: instance 0 inline at t0; wall timer for instances 1..N-1; every declared instance delivered;
//   * aperiodic network: one-shot zero-period timer running its instances back to back.
//
// Config (--cfg), one line per network:
//     net <name> <cpu|ep|ep_vendor> <period_us, 0 = aperiodic> <num_instances> <window_us> <onnx> <input.bin> <ref.bin>
// Output (--out): "t0 <tick>", "inst <net> <k> <release_tick> <start_tick> <end_tick> <cpu>",
//     "verify <net> <max_abs_err vs fp32 PyTorch ref> delivered <d>/<n> place_err <...>", "threads <n>".
// Ticks: rdtime (24 MHz on both boards' timebase: K3 24 MHz, K1 24 MHz).
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <sched.h>
#include <time.h>
#include <unistd.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include "rclcpp/rclcpp.hpp"
#include "onnxruntime_cxx_api.h"
#include "spacemit_ort_env_c_api.h"

static inline uint64_t rdtime() { uint64_t t; asm volatile("rdtime %0" : "=r"(t)); return t; }
static const double TPS = 24000000.0;

struct Inst { uint64_t rel, s, e; int cpu; };
struct Net {
  std::string name, rt, onnx, inbin, refbin; double per_us = 0; int n = 1; double win_us = 0;
  std::vector<Inst> inst; int ran = 0; std::string err; double verr = -1;
};

static std::vector<float> readf(const std::string &p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate); std::vector<float> v;
  if (!f) return v;
  size_t n = (size_t)f.tellg(); f.seekg(0); v.resize(n / 4); f.read((char *)v.data(), n); return v;
}

int main(int argc, char **argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  std::string cfg, out, board = "k3";
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--cfg" && i + 1 < argc) cfg = argv[++i];
    else if (a == "--out" && i + 1 < argc) out = argv[++i];
    else if (a == "--board" && i + 1 < argc) board = argv[++i];
    else if (a.rfind("--ros", 0) == 0) break;
    else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  std::vector<Net> nets;
  { std::ifstream f(cfg); std::string line;
    while (std::getline(f, line)) {
      std::istringstream s(line); std::string kw; s >> kw; if (kw != "net") continue;
      Net n; s >> n.name >> n.rt >> n.per_us >> n.n >> n.win_us >> n.onnx >> n.inbin >> n.refbin;
      n.inst.assign(n.n, Inst{0, 0, 0, -1});
      nets.push_back(n);
    } }
  if (nets.empty()) { fprintf(stderr, "empty config\n"); return 2; }
  rclcpp::init(argc, argv);
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "a7");

  std::mutex mu; std::condition_variable cv; int ready = 0, turn = 0; bool go = false;
  struct timespec t0_mono{}; uint64_t t0_tick = 0;
  std::vector<std::thread> th;
  for (size_t ni = 0; ni < nets.size(); ni++) {
    th.emplace_back([&, ni]() {
      Net &n = nets[ni];
      prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
      // node + runtime session construction and the warm-up run one node at a time, in config order (as a launch
      // file / main() constructs nodes one after another); the SpaceMIT EP crashed when 6 sessions were built at once
      { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return turn == (int)ni; }); }
      auto node = std::make_shared<rclcpp::Node>("net_" + n.name);
      rclcpp::executors::SingleThreadedExecutor exec;
      exec.add_node(node);
      // runtime session (the node's runtime; built before the barrier, as a node would at startup)
      Ort::SessionOptions so;
      if (n.rt == "ep" || n.rt == "ep_vendor") {
        std::vector<const char *> k, v;
        static const char *K3K[] = {"SPACEMIT_EP_INTRA_THREAD_NUM", "SPACEMIT_EP_INTER_THREAD_NUM", "SPACEMIT_EP_INTRA_THREAD_AFFINITY"};
        static const char *K3V[] = {"8", "1", "8;9;10;11;12;13;14;15"};
        static const char *K1V[] = {"4", "1", "0;1;2;3"};
        if (n.rt == "ep_vendor") for (int i = 0; i < 3; i++) { k.push_back(K3K[i]); v.push_back(board == "k1" ? K1V[i] : K3V[i]); }
        OrtStatus *st = OrtSessionOptionsSpaceMITEnvInit(so, k.data(), v.data(), k.size());
        if (st) { n.err += std::string("ep_init:") + Ort::GetApi().GetErrorMessage(st) + ";"; Ort::GetApi().ReleaseStatus(st); }
      }
      std::unique_ptr<Ort::Session> sess;
      std::vector<float> in = readf(n.inbin), ref = readf(n.refbin);
      std::vector<std::string> onames_s; std::vector<const char *> onames; std::string iname;
      std::vector<int64_t> ishape;
      try {
        sess.reset(new Ort::Session(env, n.onnx.c_str(), so));
        Ort::AllocatorWithDefaultOptions al;
        iname = sess->GetInputNameAllocated(0, al).get();
        ishape = sess->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        for (size_t i = 0; i < sess->GetOutputCount(); i++) onames_s.push_back(sess->GetOutputNameAllocated(i, al).get());
        for (auto &s : onames_s) onames.push_back(s.c_str());
      } catch (const std::exception &e) { n.err += std::string("session:") + e.what() + ";"; }
      Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      const char *inames[1] = {iname.c_str()};
      std::vector<Ort::Value> last;
      auto infer = [&]() {
        if (!sess) return;
        Ort::Value x = Ort::Value::CreateTensor<float>(mi, in.data(), in.size(), ishape.data(), ishape.size());
        last = sess->Run(Ort::RunOptions{nullptr}, inames, &x, 1, onames.data(), onames.size());
      };
      auto verify = [&]() -> double {
        if (!sess || last.empty()) return -1;
        size_t off = 0; double m = 0;
        for (auto &v : last) {
          size_t c = v.GetTensorTypeAndShapeInfo().GetElementCount(); const float *p = v.GetTensorData<float>();
          for (size_t i = 0; i < c && off + i < ref.size(); i++) {
            double d = std::fabs((double)p[i] - ref[off + i]); if (!(d == d)) d = INFINITY; if (d > m) m = d; }
          off += c;
        }
        if (off != ref.size()) n.err += "ref_size;";
        return m;
      };
      { char path[64], line[256]; snprintf(path, sizeof path, "/proc/self/task/%ld/status", (long)syscall(SYS_gettid));
        FILE *fs = fopen(path, "r");
        while (fs && fgets(line, sizeof line, fs))
          if (!strncmp(line, "Cpus_allowed_list:", 18)) { line[strcspn(line, "\n")] = 0; n.err += std::string("[") + (line + 18) + "]"; }
        if (fs) fclose(fs); }
      try { infer(); } catch (const std::exception &e) { n.err += std::string("warmup:") + e.what() + ";"; }
      double wu = verify();
      printf("=== A7_VERIFY [%s] === max_abs_err=%.9g (warm-up) rt=%s\n", n.name.c_str(), wu, n.rt.c_str());
      { std::unique_lock<std::mutex> l(mu); turn++; ready++; cv.notify_all(); cv.wait(l, [&] { return go; }); }
      clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t0_mono, nullptr);
      const uint64_t Tt = (uint64_t)(n.per_us * TPS / 1e6 + 0.5);
      auto run_one = [&]() {
        int k = n.ran; Inst &x = n.inst[k];
        x.rel = t0_tick + (n.per_us > 0 ? (uint64_t)k * Tt : 0);
        x.s = rdtime();
        try { infer(); } catch (const std::exception &e) { if (n.err.find("run:") == std::string::npos) n.err += std::string("run:") + e.what() + ";"; }
        x.e = rdtime(); x.cpu = sched_getcpu();
        n.ran++;
      };
      rclcpp::TimerBase::SharedPtr tmr;
      if (n.per_us > 0) {
        tmr = node->create_wall_timer(std::chrono::nanoseconds((int64_t)(n.per_us * 1000.0 + 0.5)), [&]() {
          if (n.ran < n.n) run_one();
          if (n.ran >= n.n) { tmr->cancel(); exec.cancel(); }
        });
        run_one();                                                          // instance 0 inline at t0
        if (n.ran < n.n) exec.spin();
      } else {
        tmr = node->create_wall_timer(std::chrono::nanoseconds(0), [&]() {
          tmr->cancel();
          while (n.ran < n.n) run_one();
          exec.cancel();
        });
        exec.spin();
      }
      n.verr = verify();
      { std::lock_guard<std::mutex> l(mu); sess.reset(); }
    });
  }
  std::string census;
  { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return ready == (int)nets.size(); });
    // thread census after every session is built and warmed up (runtime pools exist), before t0: count + affinity
    char cmd[128]; snprintf(cmd, sizeof cmd, "/proc/%d/task", (int)getpid());
    FILE *p = popen((std::string("for t in ") + cmd + "/*; do echo $(cat $t/comm):$(grep Cpus_allowed_list $t/status | cut -f2):$(cut -d' ' -f39 $t/stat); done").c_str(), "r");
    char line[256]; while (p && fgets(line, sizeof line, p)) { line[strcspn(line, "\n")] = 0; census += std::string(line) + " "; }
    if (p) pclose(p);
    struct timespec now; clock_gettime(CLOCK_MONOTONIC, &now); uint64_t tk = rdtime();
    t0_mono = now; t0_mono.tv_nsec += 50000000; if (t0_mono.tv_nsec >= 1000000000) { t0_mono.tv_sec++; t0_mono.tv_nsec -= 1000000000; }
    t0_tick = tk + (uint64_t)(0.050 * TPS);
    go = true; cv.notify_all(); }
  for (auto &t : th) t.join();
  rclcpp::shutdown();

  FILE *f = fopen(out.c_str(), "w");
  if (!f) { perror("out"); return 3; }
  fprintf(f, "t0 %llu\n", (unsigned long long)t0_tick);
  for (auto &n : nets) {
    for (int k = 0; k < n.n; k++)
      fprintf(f, "inst %s %d %llu %llu %llu %d\n", n.name.c_str(), k, (unsigned long long)n.inst[k].rel,
              (unsigned long long)n.inst[k].s, (unsigned long long)n.inst[k].e, n.inst[k].cpu);
    fprintf(f, "verify %s %.9g delivered %d/%d place_err %s\n", n.name.c_str(), n.verr, n.ran, n.n,
            n.err.empty() ? "-" : n.err.c_str());
    printf("=== A7_VERIFY [%s] === max_abs_err=%.9g delivered %d/%d %s\n", n.name.c_str(), n.verr, n.ran, n.n, n.err.c_str());
  }
  { FILE *fs = fopen("/proc/self/status", "r"); char line[256];
    while (fs && fgets(line, sizeof line, fs)) if (!strncmp(line, "Threads:", 8)) fprintf(f, "threads %s", line + 8);
    if (fs) fclose(fs); }
  fprintf(f, "census %s\n", census.c_str());
  fclose(f);
  return 0;
}
