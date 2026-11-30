/* memcontend: shared-cache / DRAM contention probe for XPU-RT's memory-contention model (memctn).
 *
 *   memcontend -v CPU -w BYTES [-M copy|read|write] [-a CPUS -A BYTES -m copy|read|write]
 *              [-p CPUS] [-c] [-t MS]
 *   memcontend -X -a CPUS [-A BYTES] [-m MODE] [-t MS]       aggressors only (next to a real workload)
 *   memcontend -S -v CPU [-t MS] < scenarios                   suite: one victim process, many scenarios
 *
 * A victim thread pinned to CPU sweeps a BYTES working set and reports the median ns per byte over repeated
 * sweeps. Access modes (victim -M, aggressors -m):
 *   copy   read one buffer, write another (default)      read   sum a buffer (no stores)
 *   write  store to a buffer (no loads)
 * While it runs:
 *   -a CPUS  aggressor threads, one per listed CPU, each sweeping its own -A BYTES buffer continuously
 *            (default 64 MiB: DRAM pressure; a size below the shared L2 gives L2 pressure);
 *   -p CPUS  poller threads that spin on shared atomic flags with sched_yield (the walker's idle workers);
 *   -c       the victim runs a register-only compute loop instead (a control: not memory sensitive).
 * Each aggressor also reports its own achieved bandwidth (bytes/ns), which is the pressure it exerted.
 * Threads pinned to a fenced core group register first (see pin()). CPU lists are comma separated.
 * Output: one JSON line.
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { COPY, READ, WRITE };
static atomic_int g_stop, g_ready;
static atomic_int g_flags[4096];

static double now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}
/* Some SoCs fence a core group off until the thread registers with the kernel
 * (SpaceMiT K3: A100 CPUs 8-15 need the TID in /proc/set_ai_thread; one-way).
 * Pinning is tried first; on failure the thread registers and retries. */
static void pin(int cpu) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    if (!pthread_setaffinity_np(pthread_self(), sizeof s, &s)) return;
    FILE *f = fopen("/proc/set_ai_thread", "w");
    if (f) { fprintf(f, "%d\n", (int)gettid()); fclose(f); }
    int rc = pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    if (rc) { fprintf(stderr, "affinity to cpu %d failed: %s\n", cpu, strerror(rc)); exit(2); }
}
static int parse_list(const char *s, int *out, int max) {
    int n = 0; if (!s || !*s) return 0;
    char *d = strdup(s), *tok, *save;
    for (tok = strtok_r(d, ",", &save); tok && n < max; tok = strtok_r(NULL, ",", &save)) out[n++] = atoi(tok);
    free(d); return n;
}
static int parse_mode(const char *s) {
    return !strcmp(s, "read") ? READ : !strcmp(s, "write") ? WRITE : COPY;
}
static const char *mode_name(int m) { return m == READ ? "read" : m == WRITE ? "write" : "copy"; }

/* One sweep over n 8-byte words; returns bytes moved (reads + writes) through *moved. */
static uint64_t sweep(int mode, const uint64_t *restrict src, uint64_t *restrict dst, size_t n, uint64_t k,
                      size_t *moved) {
    uint64_t acc = 0;
    if (mode == COPY) { for (size_t i = 0; i < n; i++) dst[i] = src[i] + k; acc = dst[n / 2]; *moved = 16 * n; }
    else if (mode == READ) { for (size_t i = 0; i < n; i++) acc += src[i]; *moved = 8 * n; }
    else { for (size_t i = 0; i < n; i++) dst[i] = k + i; acc = dst[n / 2]; *moved = 8 * n; }
    return acc;
}
/* buffers: copy uses two halves of the working set, read / write one buffer of the full working set */
static size_t words(int mode, size_t bytes) { return mode == COPY ? bytes / 16 : bytes / 8; }

typedef struct { int cpu; size_t bytes; int mode; double bpn; } arg_t;
static void *aggressor(void *p) {
    arg_t *a = p; pin(a->cpu);
    size_t n = words(a->mode, a->bytes), moved = 0, total = 0;
    uint64_t *s = aligned_alloc(64, n * 8 + 64), *d = aligned_alloc(64, n * 8 + 64);
    memset(s, 1, n * 8); memset(d, 0, n * 8);
    atomic_fetch_add(&g_ready, 1);
    uint64_t k = 0; double t0 = now_ns();
    while (!atomic_load_explicit(&g_stop, memory_order_relaxed)) { k += sweep(a->mode, s, d, n, k, &moved); total += moved; }
    a->bpn = total / (now_ns() - t0);
    free(s); free(d); return (void *)(uintptr_t)k;
}
static void *poller(void *p) {
    arg_t *a = p; pin(a->cpu);
    atomic_fetch_add(&g_ready, 1);
    unsigned i = a->cpu * 97u; long w = 0;
    while (!atomic_load_explicit(&g_stop, memory_order_relaxed)) {
        if (!atomic_load(&g_flags[i % 4096])) sched_yield();
        if ((++w & 255) == 0) atomic_store(&g_flags[(i * 31) % 4096], (int)(w & 1));  /* "done" flags */
        i++;
    }
    return NULL;
}
static void on_term(int sig) { (void)sig; atomic_store(&g_stop, 1); }
static int cmp(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }

/* Suite mode (-S): one process, victim pinned once, victim buffers kept across scenarios (physical page
 * placement changes DRAM bandwidth from process to process on some boards, so solo and contended runs must
 * share the victim's pages). Scenario lines on stdin: "WS VMODE ACPUS AWS AMODE PCPUS COMPUTE" ('-' = none). */
static struct { size_t ws; int mode; uint64_t *s, *d; } g_vbuf[32];
static int g_nvbuf;
static void victim_bufs(size_t ws, int mode, uint64_t **s, uint64_t **d, size_t *n) {
    *n = words(mode, ws);
    for (int i = 0; i < g_nvbuf; i++)
        if (g_vbuf[i].ws == ws && g_vbuf[i].mode == mode) { *s = g_vbuf[i].s; *d = g_vbuf[i].d; return; }
    *s = aligned_alloc(64, *n * 8 + 64); *d = aligned_alloc(64, *n * 8 + 64);
    memset(*s, 3, *n * 8); memset(*d, 0, *n * 8);
    if (g_nvbuf < 32) g_vbuf[g_nvbuf++] = (typeof(g_vbuf[0])){ws, mode, *s, *d};
}
/* The victim of one suite scenario. It runs in its own thread, created by the (never pinned) main thread like
 * the aggressors: pinning can register a thread with a fenced core group one-way (K3 A100), and threads
 * created by a registered thread could no longer be pinned elsewhere. */
typedef struct { int cpu, ms, mode, comp; size_t ws; double med, bpb; int ns; uint64_t k; } victim_t;
static void *victim(void *p) {
    victim_t *v = p; pin(v->cpu);
    uint64_t *s, *d; size_t n, moved = 0; uint64_t k = 1; double acc = 1.0, x = 0;
    victim_bufs(v->ws, v->mode, &s, &d, &n);
    double t_end = now_ns() + 30e6;
    while (now_ns() < t_end) x += v->comp ? 0 : sweep(v->mode, s, d, n, 1, &moved);
    static double samp[1 << 16]; int ns = 0;
    t_end = now_ns() + v->ms * 1e6;
    while (now_ns() < t_end && ns < (1 << 16)) {
        double t0 = now_ns();
        if (v->comp) { for (long i = 0; i < 200000; i++) acc = acc * 1.0000001 + 1e-9; }
        else k += sweep(v->mode, s, d, n, k, &moved);
        samp[ns++] = now_ns() - t0;
    }
    qsort(samp, ns, sizeof(double), cmp);
    v->med = samp[ns / 2]; v->ns = ns; v->k = k + (uint64_t)(acc + x) * 0;
    v->bpb = v->comp ? 0.0 : v->med / (double)moved;
    return NULL;
}
static int run_suite(int vcpu, int ms) {
    char line[1024];
    while (fgets(line, sizeof line, stdin)) {
        char vm[16], ac[512], am[16], pc[512]; size_t ws, aws; int comp;
        if (sscanf(line, "%zu %15s %511s %zu %15s %511s %d", &ws, vm, ac, &aws, am, pc, &comp) != 7) continue;
        int vmode = parse_mode(vm), amode = parse_mode(am);
        int acl[64], pcl[64];
        int na = strcmp(ac, "-") ? parse_list(ac, acl, 64) : 0, np = strcmp(pc, "-") ? parse_list(pc, pcl, 64) : 0;
        atomic_store(&g_stop, 0); atomic_store(&g_ready, 0);
        pthread_t th[128], vt; static arg_t args[128]; int nt = 0;
        for (int i = 0; i < na; i++) { args[nt] = (arg_t){acl[i], aws, amode, 0}; pthread_create(&th[nt], 0, aggressor, &args[nt]); nt++; }
        for (int i = 0; i < np; i++) { args[nt] = (arg_t){pcl[i], 0, 0, 0}; pthread_create(&th[nt], 0, poller, &args[nt]); nt++; }
        while (atomic_load(&g_ready) < nt) sched_yield();
        victim_t v = {vcpu, ms, vmode, comp, ws, 0, 0, 0, 0};
        pthread_create(&vt, 0, victim, &v);
        pthread_join(vt, 0);
        atomic_store(&g_stop, 1);
        for (int i = 0; i < nt; i++) pthread_join(th[i], 0);
        double abpn = 0;
        for (int i = 0; i < na; i++) abpn += args[i].bpn;
        printf("{\"victim_cpu\":%d,\"ws\":%zu,\"vmode\":\"%s\",\"compute\":%d,\"aggressors\":\"%s\",\"aggressor_ws\":%zu,"
               "\"amode\":\"%s\",\"pollers\":\"%s\",\"samples\":%d,\"median_ns\":%.1f,\"ns_per_byte\":%.6f,"
               "\"aggr_bytes_per_ns_mean\":%.4f,\"chk\":%.1f}\n",
               vcpu, ws, mode_name(vmode), comp, strcmp(ac, "-") ? ac : "", aws, mode_name(amode),
               strcmp(pc, "-") ? pc : "", v.ns, v.med, v.bpb, na ? abpn / na : 0.0, (double)(v.k & 1023));
        fflush(stdout);
    }
    return 0;
}

int main(int argc, char **argv) {
    int vcpu = 0, compute = 0, ms = 300, only_aggr = 0, vmode = COPY, amode = COPY, suite = 0;
    size_t ws = 1 << 20, aws = 64u << 20;
    const char *acpus = "", *pcpus = ""; int o;
    while ((o = getopt(argc, argv, "v:w:a:A:p:ct:XM:m:S")) != -1) switch (o) {
        case 'S': suite = 1; break;
        case 'v': vcpu = atoi(optarg); break;   case 'w': ws = strtoull(optarg, 0, 0); break;
        case 'a': acpus = optarg; break;         case 'A': aws = strtoull(optarg, 0, 0); break;
        case 'p': pcpus = optarg; break;         case 'c': compute = 1; break;
        case 't': ms = atoi(optarg); break;      case 'X': only_aggr = 1; break;
        case 'M': vmode = parse_mode(optarg); break;
        case 'm': amode = parse_mode(optarg); break;
        default: return 1; }
    if (suite) return run_suite(vcpu, ms);
    int ac[64], pc[64], na = parse_list(acpus, ac, 64), np = parse_list(pcpus, pc, 64);
    pthread_t th[128]; static arg_t args[128]; int nt = 0;
    for (int i = 0; i < na; i++) { args[nt] = (arg_t){ac[i], aws, amode, 0}; pthread_create(&th[nt], 0, aggressor, &args[nt]); nt++; }
    for (int i = 0; i < np; i++) { args[nt] = (arg_t){pc[i], 0, 0, 0}; pthread_create(&th[nt], 0, poller, &args[nt]); nt++; }
    while (atomic_load(&g_ready) < nt) sched_yield();
    double med = 0, bpb = 0; int ns = 0; double acc = 1.0, x = 0; uint64_t k = 1;
    if (only_aggr) {
        signal(SIGTERM, on_term); signal(SIGINT, on_term);
        double t_end = now_ns() + ms * 1e6;
        while (!atomic_load(&g_stop) && now_ns() < t_end) usleep(20000);
    } else {
        pin(vcpu);
        size_t n = words(vmode, ws), moved = 0;
        uint64_t *s = aligned_alloc(64, n * 8 + 64), *d = aligned_alloc(64, n * 8 + 64);
        memset(s, 3, n * 8); memset(d, 0, n * 8);
        double t_end = now_ns() + 50e6;                 /* 50 ms warm-up */
        while (now_ns() < t_end) x += compute ? 0 : sweep(vmode, s, d, n, 1, &moved);
        static double samp[1 << 16];
        t_end = now_ns() + ms * 1e6;
        while (now_ns() < t_end && ns < (1 << 16)) {
            double t0 = now_ns();
            if (compute) { for (long i = 0; i < 200000; i++) acc = acc * 1.0000001 + 1e-9; }
            else k += sweep(vmode, s, d, n, k, &moved);
            samp[ns++] = now_ns() - t0;
        }
        qsort(samp, ns, sizeof(double), cmp);
        med = samp[ns / 2];
        bpb = compute ? 0.0 : med / (double)moved;
    }
    atomic_store(&g_stop, 1);
    for (int i = 0; i < nt; i++) pthread_join(th[i], 0);
    double abpn = 0; int nab = 0;
    for (int i = 0; i < na; i++) { abpn += args[i].bpn; nab++; }
    printf("{\"victim_cpu\":%d,\"ws\":%zu,\"vmode\":\"%s\",\"compute\":%d,\"aggressors\":\"%s\",\"aggressor_ws\":%zu,"
           "\"amode\":\"%s\",\"pollers\":\"%s\",\"samples\":%d,\"median_ns\":%.1f,\"ns_per_byte\":%.6f,"
           "\"aggr_bytes_per_ns_mean\":%.4f,\"chk\":%.1f}\n",
           only_aggr ? -1 : vcpu, ws, mode_name(vmode), compute, acpus, aws, mode_name(amode), pcpus, ns, med, bpb,
           nab ? abpn / nab : 0.0, (double)(k & 1023) + acc + x * 0);
    return 0;
}
