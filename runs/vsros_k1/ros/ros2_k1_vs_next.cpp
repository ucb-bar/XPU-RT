// vsros_sweep K1 ROS 2 arm. Port of RoSE experiments/paper/k1_hetero_v2/ros2/mk_harness_v2.py
// (K1 v2 harness semantics) to the clean ModelBlaster API, model-agnostic: the networks come
// from a per-family C registry (ros_models[], mk_ros_registry.py) linked with the SAME
// per-model objects the XPU-RT arm's walker was built from.
//
// Semantics kept from v2: one rclcpp::Node + SingleThreadedExecutor + pinned OS thread per
// network; start barrier then one t0; periodic instance 0 released inline at t0, instances
// 1..N-1 by create_wall_timer (blocking exec.spin()), every instance delivered; aperiodic
// network(s) (period 0) run their instances one-shot back to back from t0. SCHED_OTHER.
// Added (needed for the pre-declared metric, no change to the release semantics):
//   * one untimed warm-up inference per network on its pinned hart before the barrier
//     (the XPU-RT walker's default warm start does the same);
//   * the per-dispatch trace is printed (CSV between markers), times in ns from t0,
//     CLOCK_MONOTONIC_RAW; metric A computed in-binary as well;
//   * periodic deadline misses: end > k*period + period (window = period).
// A6 (tuned ROS 2), compiled with -DROS_TUNED_POOL: an optional 5th field `width` per network; the
// executor thread is pinned to `hart` (the team's first hart) and creates a ModelBlaster pool on the
// aligned team hart..hart+width-1 (modelblaster_pool_create_on_harts, master = the executor thread),
// passed as the dispatch state's `pool` (the generated parallel_<op> wrappers then fan out).
// A5 (default ROS 2): a negative hart means NO affinity call at all (Linux places the executor
// thread); the binary then reads back /proc/self/task/*/status (Name, Cpus_allowed_list) for every
// thread once all nodes exist, and records the CPU (sched_getcpu) each instance started on.
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <dirent.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <map>
#include <set>
#include "rclcpp/rclcpp.hpp"
#ifdef ROS_TUNED_POOL
#include "modelblaster_pool.h"
#endif

extern "C" {
typedef void (*mb_fn)(void *);
struct ros_model { const char *name; const mb_fn *fns; int op_count; const void *input;
                   size_t out_bytes; const signed char *golden; size_t golden_len; };
extern const struct ros_model ros_models[];
extern const int ros_n_models;
// A13a: optional per-model flag (weak; registries without it are all int8): 1 = fp32 output/golden.
extern const int ros_model_f32[] __attribute__((weak));
}
// Layout of model_<m>_state_t (generate_skeleton.py): input, output, pool, buf_set.
struct mb_state { const void *input; void *output; void *pool; int buf_set; };

static uint64_t g_t0_ns = 0;
static inline uint64_t mono_ns() { struct timespec ts; clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec; }
static inline int64_t now_rel() { return (int64_t)(mono_ns() - g_t0_ns); }

struct TraceSlot { const char *net; uint32_t inst; int32_t did; int32_t hart; int64_t s, e; };
static std::vector<TraceSlot> g_trace;
static std::atomic<size_t> g_trace_n{0};

struct NetSpec { const ros_model *m; void *out; int hart; int width = 1; void *pool = nullptr;
                 uint64_t period_ns; uint32_t instances;
                 std::atomic<uint32_t> iters{0}; uint32_t misses = 0; int64_t max_late_ns = 0;
                 int64_t first_start = -1, last_end = 0;
                 std::atomic<long> tid{0}; std::map<int, int> cpus; };
static std::atomic<int> g_ready{0};
static std::atomic<bool> g_go{false};

static void run_graph(NetSpec *n, bool trace, int64_t release_ns) {
    mb_state st{ n->m->input, n->out, n->pool, 0 };
    uint32_t inst = n->iters.load();
    int64_t t_in = trace ? now_rel() : 0;
    if (trace && n->first_start < 0) n->first_start = t_in;
    if (trace) n->cpus[sched_getcpu()]++;
    for (int i = 0; i < n->m->op_count; ++i) {
        int64_t s = trace ? now_rel() : 0;
        n->m->fns[i](&st);
        if (trace) {
            int64_t e = now_rel();
            size_t idx = g_trace_n.fetch_add(1);
            if (idx < g_trace.size()) g_trace[idx] = {n->m->name, inst, i, n->hart, s, e};
        }
    }
    if (!trace) return;
    int64_t t_out = now_rel();
    n->last_end = t_out;
    if (n->period_ns) {
        if (t_in - release_ns > n->max_late_ns) n->max_late_ns = t_in - release_ns;
        if (t_out > release_ns + (int64_t)n->period_ns) n->misses++;
    }
    n->iters.fetch_add(1);
}
static void pin_to(int core) {
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(core, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0)
        std::fprintf(stderr, "WARNING: failed to pin to core %d\n", core);
}
static void net_thread(NetSpec *n) {
    n->tid.store((long)syscall(SYS_gettid));
    if (n->hart >= 0) pin_to(n->hart);
#ifdef ROS_TUNED_POOL
    if (n->width > 1) {
        int harts[MODELBLASTER_POOL_MAX_WORKERS];
        for (int i = 0; i < n->width; ++i) harts[i] = n->hart + i;
        n->pool = (void *)modelblaster_pool_create_on_harts(n->width, harts);
        if (!n->pool) std::fprintf(stderr, "WARNING: pool_create_on_harts(%d) failed for %s\n", n->width, n->m->name);
    }
#endif
    auto node = std::make_shared<rclcpp::Node>(std::string("mb_") + n->m->name);
    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(node);
    run_graph(n, false, 0);                       // warm-up, untimed
    g_ready.fetch_add(1);
    while (!g_go.load(std::memory_order_acquire)) std::this_thread::yield();
    if (n->period_ns == 0) {
        for (uint32_t k = 0; k < n->instances; ++k) run_graph(n, true, 0);
    } else {
        run_graph(n, true, 0);                    // instance 0 at t0
        if (n->instances > 1) {
            auto holder = std::make_shared<rclcpp::TimerBase::SharedPtr>();
            *holder = node->create_wall_timer(std::chrono::nanoseconds(n->period_ns),
                [n, &exec, holder]() {
                    uint32_t k = n->iters.load();
                    if (k >= n->instances) { (*holder)->cancel(); exec.cancel(); return; }
                    run_graph(n, true, (int64_t)k * (int64_t)n->period_ns);
                    if (n->iters.load() >= n->instances) { (*holder)->cancel(); exec.cancel(); }
                });
            exec.spin();
        }
    }
}

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    const char *spec = nullptr;
    for (int a = 1; a < argc; ++a) if (!std::strncmp(argv[a], "--nets=", 7)) spec = argv[a] + 7;
    if (!spec) {
        std::printf("usage: --nets=name:hart:period_ns:instances,...  (period_ns 0 = aperiodic)\navailable:");
        for (int i = 0; i < ros_n_models; ++i) std::printf(" %s", ros_models[i].name);
        std::printf("\n"); return 2;
    }
    std::vector<NetSpec *> nets;
    std::string s(spec);
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t c = s.find(',', pos);
        std::string tok = s.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
        if (!tok.empty()) {
            char nm[128]; int hart = 0; unsigned long long per = 0; unsigned inst = 1; int width = 1;
            if (std::sscanf(tok.c_str(), "%127[^:]:%d:%llu:%u:%d", nm, &hart, &per, &inst, &width) < 2) {
                std::fprintf(stderr, "bad net spec '%s'\n", tok.c_str()); return 2; }
            const ros_model *me = nullptr;
            for (int i = 0; i < ros_n_models; ++i) if (!std::strcmp(ros_models[i].name, nm)) me = &ros_models[i];
            if (!me) { std::fprintf(stderr, "unknown model '%s'\n", nm); return 2; }
            NetSpec *n = new NetSpec();
            n->m = me; n->out = std::calloc(me->out_bytes + 64, 1); n->hart = hart;
            n->period_ns = per; n->instances = inst; n->width = width < 1 ? 1 : width;
            nets.push_back(n);
        }
        if (c == std::string::npos) break;
        pos = c + 1;
    }
    size_t predicted = 0;
    for (auto *n : nets) predicted += (size_t)n->instances * (size_t)n->m->op_count;
    g_trace.resize(predicted + 64);
    for (auto *n : nets)
        std::printf("*** ros2_k1_vs boot: %s hart=%d width=%d period_ns=%" PRIu64 " instances=%u dispatches=%d ***\n",
                    n->m->name, n->hart, n->width, n->period_ns, n->instances, n->m->op_count);
    std::printf("*** ros2_k1_vs rows_predicted=%zu rmw=%s ***\n", predicted, rmw_get_implementation_identifier());
    std::fflush(stdout);
    std::vector<std::thread> ths;
    for (auto *n : nets) ths.emplace_back(net_thread, n);
    while (g_ready.load() < (int)nets.size()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    {   // read back every thread's affinity as the kernel reports it (before t0, not timed)
        int ntask = 0;
        if (DIR *d = opendir("/proc/self/task")) {
            while (struct dirent *de = readdir(d)) {
                if (de->d_name[0] == '.') continue;
                ntask++;
                char path[256], line[512], name[64] = "?", cpus[256] = "?";
                std::snprintf(path, sizeof path, "/proc/self/task/%s/status", de->d_name);
                if (FILE *f = std::fopen(path, "r")) {
                    while (std::fgets(line, sizeof line, f)) {
                        if (!std::strncmp(line, "Name:", 5)) std::sscanf(line + 5, "%63s", name);
                        if (!std::strncmp(line, "Cpus_allowed_list:", 18)) std::sscanf(line + 18, "%255s", cpus);
                    }
                    std::fclose(f);
                }
                const char *role = "other";
                for (auto *n : nets) if (n->tid.load() == std::atol(de->d_name)) role = n->m->name;
                std::printf("=== AFFINITY tid=%s name=%s role=%s cpus_allowed=%s ===\n", de->d_name, name, role, cpus);
            }
            closedir(d);
        }
        std::printf("=== THREADS total=%d executor_threads=%zu ===\n", ntask, nets.size());
#ifdef ROS_TUNED_POOL
        for (auto *n : nets)
            std::printf("=== POOL [%s] width=%d threads=%u ===\n", n->m->name, n->width,
                        n->pool ? modelblaster_pool_get_threads_count((modelblaster_pool_t)n->pool) : 1u);
#endif
    }
    g_t0_ns = mono_ns();
    g_go.store(true, std::memory_order_release);
    for (auto &t : ths) t.join();

    size_t rows = std::min(g_trace_n.load(), g_trace.size());
    int64_t t_min = INT64_MAX, ape_end = 0;
    for (size_t i = 0; i < rows; ++i) {
        const TraceSlot &r = g_trace[i];
        if (r.s < t_min) t_min = r.s;
        for (auto *n : nets) if (n->period_ns == 0 && !std::strcmp(n->m->name, r.net) && r.e > ape_end) ape_end = r.e;
    }
    for (auto *n : nets) {
        const signed char *o = (const signed char *)n->out; int worst = 0;
        int mi = (int)(n->m - ros_models);
        if (ros_model_f32 && ros_model_f32[mi]) {
            const float *of = (const float *)n->out, *gf = (const float *)n->m->golden;
            double e2 = 0, g2 = 0, mx = 0;
            for (size_t i = 0; i < n->m->golden_len; ++i) { double d = (double)of[i] - (double)gf[i];
                e2 += d * d; g2 += (double)gf[i] * gf[i]; if (d < 0) d = -d; if (d > mx) mx = d; }
            std::printf("=== MODELBLASTER_VERIFY_F32 [%s] === max_abs_err=%.3e rel_l2=%.3e n=%zu\n", n->m->name, mx,
                        g2 > 0 ? std::sqrt(e2 / g2) : std::sqrt(e2), n->m->golden_len);
        } else
        for (size_t i = 0; i < n->m->golden_len; ++i) { int d = (int)o[i] - (int)n->m->golden[i]; if (d < 0) d = -d; if (d > worst) worst = d; }
        std::printf("=== DELIVERY [%s] declared=%u delivered=%u period_ns=%" PRIu64 " misses=%u max_late_ns=%" PRId64
                    " first_start_ns=%" PRId64 " last_end_ns=%" PRId64 " ===\n",
                    n->m->name, n->instances, n->iters.load(), n->period_ns, n->misses, n->max_late_ns,
                    n->first_start, n->last_end);
        std::printf("=== MODELBLASTER_VERIFY [%s] === max_abs_err=%d n=%zu\n", n->m->name, worst, n->m->golden_len);
        std::printf("=== CPUS [%s] hart_arg=%d", n->m->name, n->hart);
        for (auto &kv : n->cpus) std::printf(" cpu%d:%d", kv.first, kv.second);
        std::printf(" ===\n");
    }
    std::printf("=== METRIC_A_NS %" PRId64 " rows=%zu predicted=%zu ===\n", ape_end - t_min, rows, predicted);
    std::printf("ROS_TRACE_BEGIN\nnetwork,instance,dispatch_id,hart,start_ns,end_ns\n");
    for (size_t i = 0; i < rows; ++i) {
        const TraceSlot &r = g_trace[i];
        std::printf("%s,%u,%d,%d,%" PRId64 ",%" PRId64 "\n", r.net, r.inst, r.did, r.hart, r.s, r.e);
    }
    std::printf("ROS_TRACE_END\n*** ros2_k1_vs exit ***\n");
    rclcpp::shutdown();
    return 0;
}
