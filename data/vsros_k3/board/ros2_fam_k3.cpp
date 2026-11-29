// vsros_sweep: ROS 2 (rclcpp, Humble) node-per-network baseline for the workload families on the SpacemiT K3.
//
// Semantics of the K1 v2 family harness (RoSE/experiments/paper/k1_hetero_v2/ros2/mk_harness_v2.py), on the K3:
//   * one process; one rclcpp::Node + its own SingleThreadedExecutor on its own OS thread per network, the thread
//     pinned to the network's core (and registered as an AI thread on an A100 core, which selects the A100 kernels);
//   * same kernels as the XPU-RT arm: linked against libk3rt.a (the family's threads-harness objects, main renamed),
//     k3rt_net_run() runs the network's dispatches in id order on the calling thread (width 1, no pool);
//   * start barrier: every thread builds its node and runs one warm-up inference (golden-checked), then all wait for
//     one common origin t0;
//   * periodic network: instance 0 runs inline at t0; a wall timer created at t0 carries instances 1..N-1 (it fires at
//     t0 + k*T); a late callback runs the next undelivered instance, so every declared instance is delivered;
//   * aperiodic network: a one-shot zero-period timer created at t0 runs its instances back to back.
//
// Config (--cfg), one line per network:
//     net <name> <x100|a100> <cpu> <period_us, 0 = aperiodic> <num_instances> <window_us>
// Output (--out): text, one line per instance:
//     inst <net> <k> <release_tick> <start_tick> <end_tick> <cpu>
// plus "t0 <tick>" and "verify <net> <max_abs_err>" lines; ticks = rdtime at 24 MHz.
#include <atomic>
#include <chrono>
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
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include "rclcpp/rclcpp.hpp"

extern "C" {
int k3rt_n_nets(void);
const char *k3rt_net_name(int i);
int k3rt_net_ops(int i);
void k3rt_net_run(int i, int a100, uint64_t *se, int32_t *cpu);
double k3rt_net_verify(int i);
}
static inline uint64_t rdtime() { uint64_t t; asm volatile("rdtime %0" : "=r"(t)); return t; }
static const double TPS = 24000000.0;

struct Inst { uint64_t rel, s, e; int cpu; };
struct Net {
  std::string name; bool a100 = false; int cpu = 0; double per_us = 0; int n = 1; double win_us = 0;
  int idx = -1; std::vector<Inst> inst; int ran = 0; std::string err; double verr = -1;
};

static std::string place(const Net &n) {
  std::string err;
  if (n.a100) {
    char b[32]; int k = snprintf(b, sizeof b, "%ld\n", (long)syscall(SYS_gettid));
    int fd = open("/proc/set_ai_thread", O_WRONLY);
    if (fd < 0 || write(fd, b, k) != k) err += "set_ai_thread;";
    if (fd >= 0) close(fd);
  }
  cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(n.cpu, &cs);
  if (sched_setaffinity(0, sizeof cs, &cs) != 0) err += "affinity(" + std::to_string(errno) + ");";
  prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
  return err;
}

int main(int argc, char **argv) {
  std::string cfg, out;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--cfg" && i + 1 < argc) cfg = argv[++i];
    else if (a == "--out" && i + 1 < argc) out = argv[++i];
    else if (a.rfind("--ros", 0) == 0) break;
    else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  std::vector<Net> nets;
  { std::ifstream f(cfg); std::string line;
    while (std::getline(f, line)) {
      std::istringstream s(line); std::string kw; s >> kw; if (kw != "net") continue;
      Net n; std::string kind; s >> n.name >> kind >> n.cpu >> n.per_us >> n.n >> n.win_us; n.a100 = kind == "a100";
      for (int i = 0; i < k3rt_n_nets(); i++) if (n.name == k3rt_net_name(i)) n.idx = i;
      if (n.idx < 0) { fprintf(stderr, "network %s not in libk3rt\n", n.name.c_str()); return 2; }
      n.inst.assign(n.n, Inst{0, 0, 0, -1});
      nets.push_back(n);
    } }
  if (nets.empty()) { fprintf(stderr, "empty config\n"); return 2; }
  rclcpp::init(argc, argv);

  std::mutex mu; std::condition_variable cv; int ready = 0; bool go = false;
  struct timespec t0_mono{}; uint64_t t0_tick = 0;
  std::vector<std::thread> th;
  for (size_t ni = 0; ni < nets.size(); ni++) {
    th.emplace_back([&, ni]() {
      Net &n = nets[ni];
      n.err = place(n);
      auto node = std::make_shared<rclcpp::Node>("net_" + n.name);
      rclcpp::executors::SingleThreadedExecutor exec;
      exec.add_node(node);
      k3rt_net_run(n.idx, n.a100 ? 1 : 0, nullptr, nullptr);          // warm-up, golden-checked
      double wu = k3rt_net_verify(n.idx);
      printf("=== MODELBLASTER_VERIFY [%s] === max_abs_err=%.9g (warm-up)\n", n.name.c_str(), wu);
      { std::unique_lock<std::mutex> l(mu); ready++; cv.notify_all(); cv.wait(l, [&] { return go; }); }
      clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t0_mono, nullptr);
      const uint64_t Tt = (uint64_t)(n.per_us * TPS / 1e6 + 0.5);
      auto run_one = [&]() {
        int k = n.ran; Inst &x = n.inst[k];
        x.rel = t0_tick + (n.per_us > 0 ? (uint64_t)k * Tt : 0);
        x.s = rdtime(); k3rt_net_run(n.idx, n.a100 ? 1 : 0, nullptr, nullptr); x.e = rdtime(); x.cpu = sched_getcpu();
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
      n.verr = k3rt_net_verify(n.idx);
    });
  }
  { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return ready == (int)nets.size(); });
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
    printf("=== MODELBLASTER_VERIFY [%s] === max_abs_err=%.9g delivered %d/%d %s\n", n.name.c_str(), n.verr, n.ran, n.n,
           n.err.c_str());
  }
  fclose(f);
  return 0;
}
