// vsros sweep, PREDECLARE A9 (VENTUNO Q): the ROS 2 arms on our best stack.
// Semantics = the sweep's ROS 2 harness (ventuno/ros/mk_harness_vq.py, from the K1 v2 generator): one rclcpp::Node +
// SingleThreadedExecutor + OS thread per network, instance 0 released inline at a common t0 after a start barrier,
// wall timer for instances 1..N-1 (every periodic instance delivered), aperiodic networks one-shot from t0, one untraced
// warm-up inference per network before the barrier, SCHED_OTHER, trace CSV
// (net,instance,dispatch,hart,release_ns,start_ns,end_ns; ns from t0; one row per inference, dispatch 0 = whole network).
// What changes is the network's kernel path: our three ModelBlaster backends instead of the scalar codegen objects.
//   --models=FILE   lines "NAME PLAN_PREFIX INPUT.bin"
//   --nets=NAME:BACKEND:CPU:PERIOD_US:INSTANCES:WIDTH,...
//      BACKEND neon: k3ir graph (harness_k3ir, kern_neon.c). CPU -1 + WIDTH 1 = the library default (A5: one worker,
//                    no affinity call). CPU c + WIDTH w = A6 tuned: the executor thread pins itself to c and the node's
//                    k3ir team is cores c..c+w-1 (master = the executor thread, w-1 pinned helpers; dynamic fork split
//                    as the VENTUNO walker's --team-dyn).
//      BACKEND htp:  the plan on the v75 NPU (harness_hexagon); BACKEND aocl: on the Adreno 623 (harness_adreno).
//                    The NPU and the GPU are shared devices: one process-wide context each, calls from the nodes
//                    serialised by a mutex per device (the device runs one range at a time). CPU c >= 0 pins the
//                    executor (proxy) thread, -1 leaves it unpinned.
// Output check: the last output of every node (held record 0) is written to $ROS_OUT_DIR/<net>.out and scored on garden
// The per-backend accuracy table is measured separately (bench.sh).
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include "rclcpp/rclcpp.hpp"

extern "C" {
#include "k3ir.h"
#include "htp.h"
#include "xk_qnn.h"
#ifndef NO_AOCL
#include "xk_aocl.h"
#else
typedef struct aocl_graph xk_aocl_graph;
static int xk_aocl_open(void) { return 1; }
static xk_aocl_graph *xk_aocl_load(const char *, const char *, const char *, const char *) { return nullptr; }
static int xk_aocl_nio(const xk_aocl_graph *, int) { return 0; }
static size_t xk_aocl_io_bytes(const xk_aocl_graph *, int, int) { return 0; }
static void xk_aocl_set_input(xk_aocl_graph *, int, const void *) {}
static void xk_aocl_get_output(xk_aocl_graph *, int, void *) {}
static int xk_aocl_exec(xk_aocl_graph *) { return 1; }
#endif
void k3x_setup_flags(int argc, char **argv);
void k3x_load_graph(k3_graph *g, const char *plan, const char *wb, const char *cb);
void k3x_prepare(k3_graph *g, const char *tag);
void k3x_run_ops(k3_graph *g, int i0, int i1);
}

// ---------------------------------------------------------------- k3ir teams (k3_cur_team; replaces k3mm.c's)
struct Team {
    int nw = 1;
    int cpus[8];
    std::atomic<uint32_t> gen{0};
    std::atomic<int64_t> next{0};
    std::atomic<uint32_t> ndone{0};
    std::atomic<int> msleep{0};
    std::atomic<bool> stop{false};
    int64_t n = 0, grain = 1;
    k3_range_fn fn = nullptr;
    void *ctx = nullptr;
    std::vector<std::thread> th;
};
static void team_run(Team *T, int wid)
{
    const int64_t n = T->n, q = n / (4 * T->nw);
    const int64_t ch = T->grain > q ? T->grain : (q > 0 ? q : 1);
    for (;;) {
        const int64_t i0 = T->next.fetch_add(ch, std::memory_order_relaxed);
        if (i0 >= n) break;
        T->fn(T->ctx, i0, i0 + ch < n ? i0 + ch : n, wid);
    }
}
static void fx_wait(std::atomic<uint32_t> *w, uint32_t v)
{
    struct timespec ts = {0, 2000000};
    syscall(SYS_futex, (uint32_t *)w, FUTEX_WAIT_PRIVATE, v, &ts, nullptr, 0);
}
static void fx_wake(std::atomic<uint32_t> *w) { syscall(SYS_futex, (uint32_t *)w, FUTEX_WAKE_PRIVATE, 1 << 30, nullptr, nullptr, 0); }
static inline uint64_t now_ns()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
static void pin_to(int core)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) std::fprintf(stderr, "WARNING: pin %d failed\n", core);
}
static void helper(Team *T, int wid)
{
    pin_to(T->cpus[wid]);
    static thread_local Team solo;          // nested k3_parallel calls from a helper run inline (as k3mm's solo team)
    k3_cur_team = &solo;
    uint32_t seen = 0;
    for (;;) {
        uint32_t g;
        const uint64_t t0 = now_ns();
        while ((g = T->gen.load(std::memory_order_acquire)) == seen) {
            if (now_ns() - t0 > 200000) fx_wait(&T->gen, seen);      // spin 200 us (walker --team-spin-us), then sleep
        }
        seen = g;
        if (T->stop.load()) return;
        team_run(T, wid);
        if ((int)T->ndone.fetch_add(1, std::memory_order_acq_rel) + 1 == T->nw - 1 && T->msleep.load()) fx_wake(&T->ndone);
    }
}
extern "C" int k3mm_team_size(void *t) { return ((Team *)t)->nw; }
extern "C" int k3mm_team_static(void) { return 0; }
extern "C" void k3mm_team_parallel(void *t_, int64_t n, int64_t grain, k3_range_fn fn, void *ctx)
{
    Team *T = (Team *)t_;
    if (n <= 0) return;
    if (grain < 1) grain = 1;
    if (T->nw == 1 || n <= grain) { fn(ctx, 0, n, 0); return; }
    T->n = n; T->grain = grain; T->fn = fn; T->ctx = ctx;
    T->ndone.store(0); T->next.store(0);
    T->gen.fetch_add(1, std::memory_order_acq_rel);
    fx_wake(&T->gen);
    team_run(T, 0);
    // A19 check: the master's wait for the helpers is bounded too (spin 200 us, then futex), as the walker's teams
    const uint64_t t0 = now_ns();
    for (;;) {
        const uint32_t d = T->ndone.load(std::memory_order_acquire);
        if ((int)d == T->nw - 1) break;
        if (now_ns() - t0 < 200000) continue;
        T->msleep.store(1);
        if ((int)T->ndone.load() != T->nw - 1) fx_wait(&T->ndone, d);
        T->msleep.store(0);
    }
}
extern "C" int k3mm_main(int, char **) { return 2; }

// ---------------------------------------------------------------- networks
enum { BE_NEON, BE_HTP, BE_AOCL, BE_QNN };     // BE_QNN: a QAIRT context (vendor-kernel unit, Q277) on the NPU
static std::mutex g_dev_mu[3];
struct Model { std::string name, prefix, input, win, sched, temb, ctx, qin; int ddpm = 0, attn = 0, qnn = 0; };
struct NetSpec {
    std::string name;
    int backend = BE_NEON, cpu = -1, width = 1, slot = 0;
    uint64_t period_us = 0;
    uint32_t instances = 1;
    k3_graph g{};
    htp_graph *hg = nullptr;
    xk_aocl_graph *ag = nullptr;
    xk_qnn_graph *qg = nullptr;
    Team team;
    std::vector<uint8_t> in;
    std::vector<size_t> in_b, out_b;
    std::vector<float> golden;
    int ddpm = 0, steps = 0;                // DiffuseLoco student: the k3ir ddpm driver's glue around the graph
    std::vector<uint8_t> win, sch, temb;
    std::vector<float> x;
    size_t dn = 0, dnc = 0, dne = 0;
    k3_rowinv *ri = nullptr;
    std::atomic<uint64_t> iters{0};
    std::atomic<uint64_t> max_late_us{0};
    std::atomic<bool> finished{false};
};
struct TraceSlot { const char *net; uint32_t instance; int32_t hart; uint64_t rel_ns, s, e; };
static std::vector<TraceSlot> g_trace;
static std::atomic<size_t> g_trace_n{0};
static uint64_t g_t0_ns = 0;
static std::atomic<int> g_ready{0};
static std::atomic<bool> g_go{false};
struct AffRec { std::string allowed; long tid; int cpu_first = -1, cpu_last = -1; };
static AffRec g_aff[64];

static void infer(NetSpec *n)
{
    if (n->ddpm) {                          // = k3ir.c ddpm_job (window 0), byte-identical arithmetic
        k3_graph *G = &n->g;
        const int ix = G->inputs[0], it_ = G->inputs[1], ic = G->inputs[2];
        const float *r = (const float *)n->win.data(), *temb = (const float *)n->temb.data();
        const double *sch = (const double *)n->sch.data();
        std::memcpy(G->t[ic].data, r, n->dnc * 4);
        std::memcpy(n->x.data(), r + n->dnc, n->dn * 4);
        for (int st = 0; st < n->steps; st++) {
            const double *cc = sch + st * 6;
            std::memcpy(G->t[ix].data, n->x.data(), n->dn * 4);
            std::memcpy(G->t[it_].data, temb + (size_t)cc[0] * n->dne, n->dne * 4);
            if (n->ri) k3_rowinv_apply(G, n->ri, st > 0);
            k3x_run_ops(G, 0, G->n_ops);
            const float *eps = (const float *)G->t[G->outputs[0]].data, *nz = r + n->dnc + n->dn + (size_t)st * n->dn;
            for (size_t i = 0; i < n->dn; i++) {
                float x0 = (n->x[i] - (float)cc[1] * eps[i]) / (float)cc[2];
                x0 = x0 < -1.0f ? -1.0f : (x0 > 1.0f ? 1.0f : x0);
                float mm = (float)cc[3] * x0 + (float)cc[4] * n->x[i];
                if (cc[5] > 0) mm = mm + (float)cc[5] * nz[i];
                n->x[i] = mm;
            }
        }
        if (n->ri) k3_rowinv_apply(G, n->ri, 0);
        return;
    }
    if (n->backend == BE_QNN) {             // the NPU is one device: same mutex as the htp nodes
        std::lock_guard<std::mutex> lk(g_dev_mu[BE_HTP]);
        if (xk_qnn_exec(n->qg)) { std::fprintf(stderr, "qnn exec failed %s\n", n->name.c_str()); std::exit(5); }
        return;
    }
    if (n->backend == BE_NEON) {
        const uint8_t *src = n->in.data();
        for (int i = 0; i < n->g.n_in; i++) {
            const int id = n->g.inputs[i];
            std::memcpy(n->g.t[id].data, src, n->in_b[i]);
            src += n->in_b[i];
        }
        k3x_run_ops(&n->g, 0, n->g.n_ops);
    } else if (n->backend == BE_HTP) {
        std::lock_guard<std::mutex> lk(g_dev_mu[BE_HTP]);
        const uint8_t *src = n->in.data();
        for (int i = 0; i < n->hg->g.n_in; i++) { htp_set_input(n->hg, i, src); src += n->in_b[i]; }
        htp_enqueue_ops(n->hg, 0, n->hg->g.n_ops);
        htp_finish();
    } else {
        std::lock_guard<std::mutex> lk(g_dev_mu[BE_AOCL]);
        const uint8_t *src = n->in.data();
        for (int i = 0; i < xk_aocl_nio(n->ag, 0); i++) { xk_aocl_set_input(n->ag, i, src); src += n->in_b[i]; }
        xk_aocl_exec(n->ag);
    }
}
static double verify(NetSpec *n)
{   // the last inference's output (input = held record 0) -> $ROS_OUT_DIR/<net>.out; scored on garden against the
    // fp32 PyTorch output of the same record (rel-L2) and the backend's standalone output (bench.sh)
    std::vector<float> out;
    for (size_t o = 0; o < n->out_b.size(); o++) {
        std::vector<float> b(n->out_b[o] / 4);
        if (n->ddpm) { b.assign(n->x.begin(), n->x.end()); out.insert(out.end(), b.begin(), b.end()); break; }
        if (n->backend == BE_QNN) { std::memcpy(b.data(), xk_qnn_buf(n->qg, 1, (int)o), n->out_b[o]); out.insert(out.end(), b.begin(), b.end()); continue; }
        if (n->backend == BE_NEON) std::memcpy(b.data(), n->g.t[n->g.outputs[o]].data, n->out_b[o]);
        else if (n->backend == BE_HTP) htp_get_output(n->hg, (int)o, b.data());
        else xk_aocl_get_output(n->ag, (int)o, b.data());
        out.insert(out.end(), b.begin(), b.end());
    }
    if (const char *d = std::getenv("ROS_OUT_DIR")) {
        std::string p = std::string(d) + "/" + n->name + ".out";
        FILE *f = std::fopen(p.c_str(), "wb");
        if (f) { std::fwrite(out.data(), 4, out.size(), f); std::fclose(f); }
    }
    std::printf("=== MB_OUT [%s] floats=%zu ===\n", n->name.c_str(), out.size());
    return 0;
}
static void run_inst(NetSpec *n, uint64_t release_us)
{
    const uint64_t s = now_ns() - g_t0_ns;
    const uint32_t inst = (uint32_t)n->iters.load();
    if (s / 1000 > release_us) { uint64_t l = s / 1000 - release_us; if (l > n->max_late_us.load()) n->max_late_us.store(l); }
    if (g_aff[n->slot].cpu_first < 0) g_aff[n->slot].cpu_first = sched_getcpu();
    infer(n);
    const uint64_t e = now_ns() - g_t0_ns;
    g_aff[n->slot].cpu_last = sched_getcpu();
    const size_t idx = g_trace_n.fetch_add(1);
    if (idx < g_trace.size()) g_trace[idx] = {n->name.c_str(), inst, n->cpu, release_us * 1000ULL, s, e};
    n->iters.fetch_add(1);
}
static std::string proc_field(const char *path, const char *key)
{
    FILE *f = std::fopen(path, "r");
    if (!f) return "?";
    char line[512];
    std::string v = "?";
    size_t kl = std::strlen(key);
    while (std::fgets(line, sizeof line, f))
        if (!std::strncmp(line, key, kl)) {
            v = line + kl;
            while (!v.empty() && (v.back() == '\n' || v.back() == ' ' || v.back() == '\t')) v.pop_back();
            size_t a = v.find_first_not_of(" \t");
            v = a == std::string::npos ? "" : v.substr(a);
            break;
        }
    std::fclose(f);
    return v;
}
static void net_thread(NetSpec *n)
{
    if (n->cpu >= 0) pin_to(n->cpu);       // A5 default: cpu -1 -> no affinity call
    if (n->backend == BE_NEON) {
        n->team.nw = n->width;
        for (int i = 0; i < n->width; i++) n->team.cpus[i] = n->cpu + i;
        for (int i = 1; i < n->width; i++) n->team.th.emplace_back(helper, &n->team, i);
        k3_cur_team = &n->team;             // width 1: the network runs on this thread alone
    }
    auto node = std::make_shared<rclcpp::Node>(std::string("mb_") + n->name);
    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(node);
    infer(n);                               // untraced warm-up inference (as the sweep's ROS 2 harness)
    {
        long tid = (long)syscall(SYS_gettid);
        char p[96];
        std::snprintf(p, sizeof p, "/proc/self/task/%ld/status", tid);
        g_aff[n->slot].tid = tid;
        g_aff[n->slot].allowed = proc_field(p, "Cpus_allowed_list:");
    }
    g_ready.fetch_add(1);
    while (!g_go.load(std::memory_order_acquire)) std::this_thread::yield();
    if (n->period_us == 0) {
        for (uint32_t k = 0; k < n->instances; k++) run_inst(n, 0);
    } else {
        run_inst(n, 0);
        if (n->instances > 1) {
            auto holder = std::make_shared<rclcpp::TimerBase::SharedPtr>();
            *holder = node->create_wall_timer(std::chrono::microseconds(n->period_us), [n, &exec, holder]() {
                uint64_t k = n->iters.load();
                if (k >= n->instances) { (*holder)->cancel(); exec.cancel(); return; }
                run_inst(n, k * n->period_us);
                if (n->iters.load() >= n->instances) { (*holder)->cancel(); exec.cancel(); }
            });
            exec.spin();
        }
    }
    n->finished.store(true);
}

static std::vector<uint8_t> read_all(const std::string &p)
{
    FILE *f = std::fopen(p.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", p.c_str()); std::exit(2); }
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> v((size_t)n);
    if (std::fread(v.data(), 1, (size_t)n, f) != (size_t)n) std::exit(2);
    std::fclose(f);
    return v;
}

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    const char *spec = nullptr, *mf = nullptr;
    for (int a = 1; a < argc; ++a) {
        if (!std::strncmp(argv[a], "--nets=", 7)) spec = argv[a] + 7;
        if (!std::strncmp(argv[a], "--models=", 9)) mf = argv[a] + 9;
    }
    if (!spec || !mf) { std::printf("usage: --models=FILE --nets=NAME:BACKEND:CPU:PERIOD_US:INSTANCES:WIDTH,...\n"); return 2; }
    {   // k3ir global flags: the NEON kernels, defaults otherwise
        char a0[] = "ros_a9", a1[] = "--backend", a2[] = "neon";
        char *av[] = {a0, a1, a2, nullptr};
        k3x_setup_flags(3, av);
    }
    static Team main_team;                  // width-1 team for preparation on the main thread (no global pool)
    k3_cur_team = &main_team;
    std::map<std::string, Model> models;
    {
        FILE *f = std::fopen(mf, "r");
        // "NAME PREFIX INPUT" | "NAME run ATTN PREFIX INPUT" | "NAME ddpm ATTN PREFIX WIN SCHED TEMB"
        char line[2048];
        while (f && std::fgets(line, sizeof line, f)) {
            char t[7][512];
            int k = std::sscanf(line, "%511s %511s %511s %511s %511s %511s %511s", t[0], t[1], t[2], t[3], t[4], t[5], t[6]);
            if (k < 3) continue;
            Model m;
            m.name = t[0];
            if (!std::strcmp(t[1], "run") && k >= 5) { m.attn = std::atoi(t[2]); m.prefix = t[3]; m.input = t[4]; }
            else if (!std::strcmp(t[1], "qnn") && k >= 4) { m.qnn = 1; m.ctx = t[2]; m.qin = t[3]; }
            else if (!std::strcmp(t[1], "ddpm") && k >= 7) { m.ddpm = 1; m.attn = std::atoi(t[2]); m.prefix = t[3]; m.win = t[4]; m.sched = t[5]; m.temb = t[6]; }
            else { m.prefix = t[1]; m.input = t[2]; }
            models[m.name] = m;
        }
        if (f) std::fclose(f);
    }
    std::vector<NetSpec *> nets;
    bool htp_on = false, aocl_on = false;
    // our htp PD (unsigned, own skel) must be set up before a QNN context opens its cDSP session in this process
    // share mode (VTCM + HMX acquired per range) also when ROS_HTP_SHARE=1: the S2 one-process-per-node layout runs
    // several htp sessions (one per process) on the one NPU
    if (std::strstr(spec, ":htp:")) { htp_init(1 | ((std::strstr(spec, ":qnn:") || std::getenv("ROS_HTP_SHARE")) ? 0x100 : 0)); htp_on = true; }
    std::string s(spec);
    for (size_t pos = 0; pos <= s.size();) {
        size_t c = s.find(',', pos);
        std::string tok = s.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
        if (!tok.empty()) {
            char nm[128], be[16];
            int cpu = -1, width = 1;
            unsigned long long per = 0;
            unsigned inst = 1;
            if (std::sscanf(tok.c_str(), "%127[^:]:%15[^:]:%d:%llu:%u:%d", nm, be, &cpu, &per, &inst, &width) < 3) {
                std::fprintf(stderr, "bad net spec '%s'\n", tok.c_str());
                return 2;
            }
            if (!models.count(nm)) { std::fprintf(stderr, "unknown model %s\n", nm); return 2; }
            NetSpec *n = new NetSpec();
            n->name = nm;
            n->backend = !std::strcmp(be, "htp") ? BE_HTP : !std::strcmp(be, "aocl") ? BE_AOCL : !std::strcmp(be, "qnn") ? BE_QNN : BE_NEON;
            n->cpu = cpu; n->period_us = per; n->instances = inst ? inst : 1; n->width = width < 1 ? 1 : width;
            n->slot = (int)nets.size();
            const Model &m = models[nm];
            std::string p0 = m.prefix + ".plan", p1 = m.prefix + ".wblob", p2 = m.prefix + ".cblob";
            if ((m.qnn != 0) != (n->backend == BE_QNN)) { std::fprintf(stderr, "%s: backend qnn <-> qnn model line\n", nm); return 2; }
            if (n->backend == BE_QNN) {
                static xk_qnn_be *qbe;
                if (!qbe) qbe = xk_qnn_open("libQnnHtp.so", "burst", 9999);
                if (!qbe) { std::fprintf(stderr, "QNN HTP unavailable\n"); return 2; }
                n->qg = xk_qnn_load(qbe, m.ctx.c_str(), 100);
                if (!n->qg) return 2;
                xk_qnn_bind_rest(n->qg);
                FILE *qf = std::fopen(m.qin.c_str(), "r");     // name:=file per input (raw, staged once)
                char tk[1024];
                while (qf && std::fscanf(qf, "%1023s", tk) == 1) {
                    char *e = std::strstr(tk, ":=");
                    if (!e) continue;
                    *e = 0;
                    int ii = xk_qnn_io_index(n->qg, 0, tk);
                    if (ii < 0) { std::fprintf(stderr, "qnn: no input %s\n", tk); return 2; }
                    std::vector<uint8_t> v = read_all(e + 2);
                    if (v.size() != xk_qnn_io_bytes(n->qg, 0, ii)) { std::fprintf(stderr, "qnn: %s size\n", tk); return 2; }
                    std::memcpy(xk_qnn_buf(n->qg, 0, ii), v.data(), v.size());
                }
                if (qf) std::fclose(qf);
                for (int i = 0; i < xk_qnn_nio(n->qg, 1); i++) n->out_b.push_back(xk_qnn_io_bytes(n->qg, 1, i));
                nets.push_back(n);
                if (c == std::string::npos) break;
                pos = c + 1;
                continue;
            }
            if (m.ddpm && n->backend != BE_NEON) { std::fprintf(stderr, "%s: ddpm only on neon\n", nm); return 2; }
            if (n->backend == BE_NEON) {
                k3x_load_graph(&n->g, p0.c_str(), p1.c_str(), p2.c_str());
                { extern int k3_attn_mode; k3_attn_mode = m.attn; }      // per model, as k3mm's model line
                k3x_prepare(&n->g, nm);
                for (int i = 0; i < n->g.n_in; i++) n->in_b.push_back((size_t)n->g.t[n->g.inputs[i]].nelem * k3_esz(n->g.t[n->g.inputs[i]].dtype));
                for (int i = 0; i < n->g.n_out; i++) n->out_b.push_back((size_t)n->g.t[n->g.outputs[i]].nelem * k3_esz(n->g.t[n->g.outputs[i]].dtype));
            } else if (n->backend == BE_HTP) {
                if (!htp_on) { htp_init(1 | (std::strstr(spec, ":qnn:") ? 0x100 : 0)); htp_on = true; }   // lane shared with QNN
                n->hg = htp_load(p0.c_str(), p1.c_str(), p2.c_str(), nm);
                htp_prepare(n->hg);
                for (int i = 0; i < n->hg->g.n_in; i++) n->in_b.push_back(htp_tbytes(n->hg, n->hg->g.inputs[i]));
                for (int i = 0; i < n->hg->g.n_out; i++) n->out_b.push_back(htp_tbytes(n->hg, n->hg->g.outputs[i]));
            } else {
                if (!aocl_on) { if (xk_aocl_open()) { std::fprintf(stderr, "aocl unavailable\n"); return 2; } aocl_on = true; }
                n->ag = xk_aocl_load(p0.c_str(), p1.c_str(), p2.c_str(), nm);
                for (int i = 0; i < xk_aocl_nio(n->ag, 0); i++) n->in_b.push_back(xk_aocl_io_bytes(n->ag, 0, i));
                for (int i = 0; i < xk_aocl_nio(n->ag, 1); i++) n->out_b.push_back(xk_aocl_io_bytes(n->ag, 1, i));
            }
            if (m.ddpm) {
                n->ddpm = 1;
                n->win = read_all(m.win); n->sch = read_all(m.sched); n->temb = read_all(m.temb);
                n->steps = (int)(n->sch.size() / 48);
                n->dn = (size_t)n->g.t[n->g.inputs[0]].nelem; n->dnc = (size_t)n->g.t[n->g.inputs[2]].nelem;
                n->dne = (size_t)n->g.t[n->g.inputs[1]].nelem;
                n->x.resize(n->dn);
                n->out_b.assign(1, n->dn * 4);
                if (n->steps > 1) { const int var[2] = {n->g.inputs[0], n->g.inputs[1]}; n->ri = k3_rowinv_plan(&n->g, var, 2); }
            } else {
                n->in = read_all(m.input);
                size_t inb = 0;
                for (size_t b : n->in_b) inb += b;
                n->in.resize(inb);          // first record
            }
            // golden: the k3ir reference (kern_ref) output of the same record, computed below once per network
            nets.push_back(n);
        }
        if (c == std::string::npos) break;
        pos = c + 1;
    }
    size_t predicted = 0;
    for (auto *n : nets) predicted += n->instances;
    g_trace.resize(predicted + 64);
    for (auto *n : nets)
        std::printf("*** ros_a9 boot: %s backend=%d cpu=%d width=%d period_us=%" PRIu64 " instances=%u ***\n", n->name.c_str(),
                    n->backend, n->cpu, n->width, n->period_us, n->instances);
    std::printf("*** ros_a9 rmw=%s ***\n", rmw_get_implementation_identifier());
    std::fflush(stdout);
    std::vector<std::thread> ths;
    for (auto *n : nets) ths.emplace_back(net_thread, n);
    while (g_ready.load() < (int)nets.size()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (const char *t0s = std::getenv("ROS_T0_NS")) {   // S2 one process per node: a common t0 (CLOCK_MONOTONIC) for all processes
        const uint64_t t0 = std::strtoull(t0s, nullptr, 10);
        if (now_ns() > t0) std::fprintf(stderr, "WARNING: ready %.1f ms after the common t0\n", (now_ns() - t0) / 1e6);
        while (now_ns() < t0) std::this_thread::sleep_for(std::chrono::microseconds(200));
        g_t0_ns = t0;
    } else
        g_t0_ns = now_ns();
    g_go.store(true, std::memory_order_release);
    std::string threads_at_go = proc_field("/proc/self/status", "Threads:");
    for (auto &t : ths) t.join();
    for (auto *n : nets)
        std::printf("=== AFFINITY [%s] backend=%d width=%d cpu_arg=%d tid=%ld Cpus_allowed_list=%s cpu_first=%d cpu_last=%d ===\n",
                    n->name.c_str(), n->backend, n->width, n->cpu, g_aff[n->slot].tid, g_aff[n->slot].allowed.c_str(),
                    g_aff[n->slot].cpu_first, g_aff[n->slot].cpu_last);
    std::printf("=== PROCESS Threads_at_t0=%s nets=%zu main_Cpus_allowed_list=%s ===\n", threads_at_go.c_str(), nets.size(),
                proc_field("/proc/self/status", "Cpus_allowed_list:").c_str());
    for (auto *n : nets)
        std::printf("=== DELIVERY [%s] declared=%u delivered=%" PRIu64 " max_late_us=%" PRIu64 " ===\n", n->name.c_str(),
                    n->instances, n->iters.load(), n->max_late_us.load());
    for (auto *n : nets) verify(n);
    size_t nr = g_trace_n.load();
    if (nr > g_trace.size()) nr = g_trace.size();
    if (const char *tp = std::getenv("ROS_TRACE_OUT")) {
        FILE *f = std::fopen(tp, "w");
        if (f) {
            std::fprintf(f, "net,instance,dispatch,hart,release_ns,start_ns,end_ns\n");
            for (size_t i = 0; i < nr; ++i)
                std::fprintf(f, "%s,%u,0,%d,%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n", g_trace[i].net, g_trace[i].instance,
                             g_trace[i].hart, g_trace[i].rel_ns, g_trace[i].s, g_trace[i].e);
            std::fclose(f);
        }
    }
    std::printf("*** ros_a9 exit ***\n");
    for (auto *n : nets) {
        if (n->backend == BE_NEON && n->width > 1) {
            n->team.stop.store(true);
            n->team.gen.fetch_add(1);
            fx_wake(&n->team.gen);
            for (auto &t : n->team.th) t.join();
        }
    }
    std::fflush(stdout);
    std::_Exit(0);   // skip static destructors / DSP session teardown ordering issues
}
