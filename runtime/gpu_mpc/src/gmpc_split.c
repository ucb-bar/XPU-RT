/* gmpc_split.c (idle-opt): heterogeneous CPU+GPU backend of gmpc (GMPC_SPLIT). Every annealing iteration is split by
 * sample range: the GPU (gmpc_rt.c, program built with -DSPLIT) rolls out samples [0, ng) and the CPU team (gmpc_cpu.c,
 * own workers, GMPC_CPU_W / GMPC_CPU_PIN as the CPU backend) samples [ng, N] including the unperturbed mean sample. Both
 * sides draw the same deterministic noise gm_normal(seed, it, n, j) for their own samples. Per iteration the host:
 *   1. launches the GPU range (nodes -> node buffer, one rollout launch, flush),
 *   2. runs its own CPU part as worker 0 of the team (iteration 0 first builds the CPU maps while the GPU starts),
 *   3. polls the host-visible flag the GPU's last work-group writes (no clFinish),
 *   4. computes the softmax update once (double, gmpc_update's order over the concatenated samples), the new nodes.
 * Split ratio: GMPC_SPLIT_NG=n fixes the GPU's samples (reproducible plans); otherwise adaptive: an EMA (GMPC_SPLIT_ALPHA,
 * 0.3) of each side's samples per ms (GPU: launch call -> kernel end from the event, CPU: team part time) sets ng so both
 * sides finish together, in GPU quanta of GMPC_SPLIT_Q samples (default WG / 4 = 16), from GMPC_SPLIT_NG0 (N1 / 2).
 * The CPU team spins GMPC_CPU_SPIN_US (default 2000 here) for the next job, then sleeps on a futex; the plan start wakes it.
 * GMPC_SPLIT_PROXY=cpu: the GPU launch / poll runs on a proxy thread pinned to that CPU (as the walker's GPU proxies on
 * CPUs 6-7) instead of the caller (worker 0 of the CPU team); the proxy spins between jobs of a plan and sleeps (bounded
 * spin, GMPC_SPLIT_PROXY_SPIN_US, default 3000) between plans; GMPC_SPLIT_PROXY_FIFO=prio runs it SCHED_FIFO (vq-integ2).
 * vq-integ2: gmpc_cpu_set_par on a split handle runs the CPU half's groups over that fork-join (the XPU-RT walker's team)
 * instead of the own workers (open with cpu_threads 1); same groups and arithmetic, so the same plan bytes.
 * GMPC_SPLIT_STATS=1: per-iteration time breakdown at close. Numerics: GPU and CPU rewards of a sample differ at the fp32
 * level (fast-math OpenCL vs NEON FMA), so a split plan matches neither single-device plan bit for bit; with ng = 0 it is
 * the CPU backend's plan byte for byte. */
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#include "gmpc_int.h"
#include "gmpc_idx.h"
#if defined(GMPC_VL) && GMPC_VL != 4
#error the split backend assumes four samples per CPU group (GMPC_VL 4)
#endif

void gmpc_cpu_set_spin(struct gmpc *g, double us);

typedef struct {
    struct gmpc *gg, *gc;
    int ng, fixed, q, ngmax, last_ng;
    double alpha, rg, rc;
    float *crew, *cYs;
    const float *gYs;
    /* stats (sums over iterations / plans) */
    int stats;
    long nit, nplan, nfb, ngmin_seen, ngmax_seen;
    double s_penq, s_wall, s_enq, s_maps, s_cpu, s_wait, s_upd, s_pre, s_dev, s_ready, s_iter, s_sync, s_gidle;
    double s_it0, s_itn; long n_it0, n_itn;
    /* proxy */
    int proxy, proxy_on;
    pthread_t pth;
    atomic_int pgo, pdone, pquit, psleep;
    const gmpc_input *pin; const float *pYb; int pit, png, pfirst, perr, pfb; void *pev; double penq, pseen;
    long pspin_ns;
    int pfifo;
    double wspin_ms;            /* vq-integ2: bounded spin of the master's wait for the GPU half, then 20 us sleeps */
    long nslept;
} split;

static void proxy_job(split *S)
{
    double ta = gmpc_now_ms();
    if (S->pfirst && gmpc_gpu_split_begin(S->gg, S->pin)) { S->perr = 1; return; }
    int seq = gmpc_gpu_split_iter(S->gg, S->pYb, S->pin->seed, S->pit, S->png, &S->pev);
    if (seq < 0) { S->perr = 1; return; }
    S->penq = gmpc_now_ms() - ta;
    const float *grew, *gYs;
    S->pfb = gmpc_gpu_split_wait(S->gg, seq, &grew, &gYs);
    S->gYs = gYs;
    memcpy(S->crew, grew, (size_t)S->png * 4);
    S->pseen = gmpc_now_ms();
}

static void pfutex(atomic_int *a, int op, int v) { syscall(SYS_futex, (int *)a, op, v, NULL, NULL, 0); }

static void *proxy_main(void *arg)
{
    split *S = arg;
    if (S->proxy >= 0) { cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(S->proxy, &cs); pthread_setaffinity_np(pthread_self(), sizeof cs, &cs); }
    if (S->pfifo > 0) {         /* vq-integ2: the walker's --fifo priority for the proxy (read at open) */
        struct sched_param sp = {.sched_priority = S->pfifo};
        if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp)) fprintf(stderr, "gmpc: split proxy: SCHED_FIFO %d refused\n", sp.sched_priority);
    }
    int seen = 0;
    for (;;) {
        double tend = gmpc_now_ms() + S->pspin_ns * 1e-6;
        int gen, k = 0;
        while ((gen = atomic_load_explicit(&S->pgo, memory_order_acquire)) == seen) {
            if (atomic_load(&S->pquit)) return NULL;
            if (++k == 64) {    /* vq-integ2: past the spin budget, sleep on a futex (was a 50 us nanosleep poll) */
                k = 0;
                if (gmpc_now_ms() > tend) {
                    atomic_store(&S->psleep, 1);
                    if (atomic_load(&S->pgo) == seen && !atomic_load(&S->pquit)) pfutex(&S->pgo, FUTEX_WAIT_PRIVATE, seen);
                    atomic_store(&S->psleep, 0);
                    tend = gmpc_now_ms() + S->pspin_ns * 1e-6;      /* woken (job or prewake): a fresh spin budget */
                }
            }
        }
        seen = gen;
        if (atomic_load(&S->pquit)) return NULL;
        proxy_job(S);
        atomic_store_explicit(&S->pdone, gen, memory_order_release);
    }
}

/* gmpc_update over rows [0, nA) from YsA and [nA, N] from YsB (same order and arithmetic: nA = 0 is gmpc_update) */
static void upd_seg(const struct gmpc *g, const float *rew, const float *YsA, int nA, const float *YsB, float *nodes, float *rmean)
{
    int N1 = g->N + 1, K = (g->HN + 1) * 12;
    double m = 0, v = 0, rmax = -1e300;
    for (int n = 0; n < N1; n++) { m += rew[n]; if (rew[n] > rmax) rmax = rew[n]; }
    m /= N1;
    for (int n = 0; n < N1; n++) v += (rew[n] - m) * (rew[n] - m);
    double sd = sqrt(v / N1), T = g->c.temp, base, sc;
    if (g->P[GP_UPD] == 0) { base = rew[N1 - 1]; sc = 1 / ((sd + 1e-6) * T); }
    else { base = rmax; sc = 1 / T; }
    double lmax = (rmax - base) * sc, S = 0, acc[(GMPC_MAXHN + 1) * 12] = {0};
    for (int n = 0; n < N1; n++) {
        double w = exp((rew[n] - base) * sc - lmax);
        const float *y = (n < nA ? YsA : YsB) + (size_t)n * K;
        S += w;
        for (int i = 0; i < K; i++) acc[i] += w * y[i];
    }
    for (int i = 0; i < K; i++) nodes[i] = (float)(acc[i] / S);
    if (rmean) *rmean = (float)m;
}

static int clamp_ng(split *S, double x)
{
    int ng = (int)lround(x / S->q) * S->q;
    if (ng < 0) ng = 0;
    if (ng > S->ngmax) ng = S->ngmax;
    return ng;
}

static int split_plan(struct gmpc *g, const gmpc_input *in, gmpc_output *out)
{
    split *S = g->impl;
    double t0 = gmpc_now_ms();
    int nd = in->ndiffuse ? in->ndiffuse : g->c.ndiffuse, K = g->HN + 1, N1 = g->N + 1, ngr = (N1 + 3) / 4;
    int ng = S->ng;
    memcpy(S->gg->P, g->P, sizeof g->P);     /* gmpc_set_param on the split handle */
    memcpy(S->gc->P, g->P, sizeof g->P);
    gmpc_cpu_split_wake(S->gc);
    float Yb[(GMPC_MAXHN + 1) * 12], rmean = 0;
    memcpy(Yb, out->nodes, K * 48);
    if (ng > 0 && !S->proxy_on && gmpc_gpu_split_begin(S->gg, in)) return -1;
    void *ev[GMPC_MAXND] = {0};
    double enq[GMPC_MAXND], maps[GMPC_MAXND], cpu[GMPC_MAXND], wt[GMPC_MAXND], upd[GMPC_MAXND], itw[GMPC_MAXND];
    const float *grew = NULL, *gYs = NULL;
    for (int it = 0; it < nd; it++) {
        double ta = gmpc_now_ms();
        int seq = 0, pg = 0;
        if (ng > 0 && S->proxy_on) {          /* hand the launch + poll to the proxy */
            S->pin = in; S->pYb = Yb; S->pit = it; S->png = ng; S->pfirst = it == 0; S->pev = NULL;
            pg = atomic_fetch_add(&S->pgo, 1) + 1;
            if (atomic_load(&S->psleep)) pfutex(&S->pgo, FUTEX_WAKE_PRIVATE, 1);
        } else if (ng > 0) seq = gmpc_gpu_split_iter(S->gg, Yb, in->seed, it, ng, &ev[it]);
        if (seq < 0) return -1;
        double tb = gmpc_now_ms();
        if (it == 0) gmpc_cpu_split_begin(S->gc, in);
        double tm = gmpc_now_ms();
        gmpc_cpu_split_run(S->gc, Yb, it, ng / 4, ngr, it == nd - 1 ? out->traj : NULL);
        double tc = gmpc_now_ms();
        if (ng > 0 && S->proxy_on) {
            /* vq-integ2: bounded spin, then 20 us sleeps: an unbounded spin of a SCHED_FIFO team master (the walker) on
             * an A78C starved a kernel worker the GPU submission needed until RT throttling (0.9-1.9 s stalls of the GPU
             * half's queued -> start in 4 of ~30 walker runs) */
            double tw = gmpc_now_ms() + S->wspin_ms; int kk = 0, sl = 0;
            while (atomic_load_explicit(&S->pdone, memory_order_acquire) != pg)
                if (++kk == 64) { kk = 0; if (gmpc_now_ms() > tw) { struct timespec ts = {0, 20000}; nanosleep(&ts, NULL); sl = 1; } }
            S->nslept += sl;
            if (S->perr) return -1;
            S->nfb += S->pfb; ev[it] = S->pev; gYs = S->gYs; S->s_penq += S->penq;
        } else if (ng > 0) { S->nfb += gmpc_gpu_split_wait(S->gg, seq, &grew, &gYs); memcpy(S->crew, grew, (size_t)ng * 4); }
        double td = gmpc_now_ms();
        upd_seg(g, S->crew, gYs, ng, S->cYs, Yb, &rmean);
        double te = gmpc_now_ms();
        enq[it] = tb - ta; maps[it] = tm - tb; cpu[it] = tc - tm; wt[it] = td - tc; upd[it] = te - td; itw[it] = te - ta;
    }
    S->gYs = gYs; S->last_ng = ng;
    memcpy(out->nodes, Yb, K * 48);
    out->rew_mean = rmean; out->rew_nominal = S->crew[g->N];
    if (out->u0) {
        float u[(GMPC_MAXH + 1) * 12];
        gmpc_nodes_to_u(g, out->nodes, u);
        for (int i = 0; i < 12; i++) {
            float a = u[i] < -1 ? -1 : (u[i] > 1 ? 1 : u[i]);
            int k = i % 3;
            out->u0[i] = g->P[GP_JLO0 + 2 * k] + (a + 1) * 0.5f * (g->P[GP_JHI0 + 2 * k] - g->P[GP_JLO0 + 2 * k]);
        }
    }
    out->t_wall_ms = out->t_dev_ms = gmpc_now_ms() - t0;
    out->t_enq_ms = 0; out->t_pre_ms = 0; out->t_tail_ms = 0;
    /* after the measured wall: device times, statistics, the next plan's split */
    double sg = 0, sc = 0; int na = 0;
    for (int it = 0; it < nd; it++) {
        double pre = 0, dev = 0, ready = 0;
        if (ev[it]) { gmpc_gpu_split_evtimes(ev[it], &pre, &dev); ready = enq[it] + pre + dev; }   /* proxy: enq = the post */
        double busy = dev > cpu[it] + maps[it] ? dev : cpu[it] + maps[it];
        S->s_enq += enq[it]; S->s_maps += maps[it]; S->s_cpu += cpu[it]; S->s_wait += wt[it]; S->s_upd += upd[it];
        S->s_pre += pre; S->s_dev += dev; S->s_ready += ready; S->s_iter += itw[it]; S->s_sync += itw[it] - busy;
        S->s_gidle += itw[it] - dev;
        if (it == 0) { S->s_it0 += itw[it]; S->n_it0++; } else { S->s_itn += itw[it]; S->n_itn++; }
        S->nit++;
        out->t_enq_ms += enq[it]; out->t_pre_ms += pre;
        if (it > 0 || nd == 1) { sg += ready; sc += cpu[it]; na++; }
    }
    S->s_wall += out->t_wall_ms; S->nplan++;
    if (ng < S->ngmin_seen) S->ngmin_seen = ng;
    if (ng > S->ngmax_seen) S->ngmax_seen = ng;
    if (!S->fixed && na) {
        sg /= na; sc /= na;
        int nc = N1 - ng;
        if (ng > 0 && sg > 0) { double r = ng / sg; S->rg = S->rg > 0 ? (1 - S->alpha) * S->rg + S->alpha * r : r; }
        if (nc > 0 && sc > 0) { double r = nc / sc; S->rc = S->rc > 0 ? (1 - S->alpha) * S->rc + S->alpha * r : r; }
        if (S->rg > 0 && S->rc > 0) {
            double x = N1 * S->rg / (S->rg + S->rc);
            if (fabs(x - S->ng) > 0.6 * S->q) S->ng = clamp_ng(S, x);
        }
    }
    return 0;
}

/* vq-integ2: the CPU half's sample groups over an external fork-join (the XPU-RT walker's team; open with cpu_threads 1) */
void gmpc_split_set_par(struct gmpc *g, gmpc_par_fn par, void *pctx)
{
    split *S = g->impl;
    gmpc_cpu_set_par(S->gc, par, pctx);
}
/* vq-integ2: the GPU share of the next plans (fixed ng) */
int gmpc_split_ng(const struct gmpc *g)
{
    const split *S = g->impl;
    return S->ng;
}

void gmpc_split_prewake(struct gmpc *g)
{
    split *S = g->impl;
    gmpc_cpu_split_wake(S->gc);
    if (S->proxy_on && atomic_load(&S->psleep)) pfutex(&S->pgo, FUTEX_WAKE_PRIVATE, 1);   /* vq-integ2: the proxy spins again */
}

static int split_last(struct gmpc *g, float *rew, float *Ys)
{
    split *S = g->impl;
    size_t N1 = g->N + 1, NK = (size_t)(g->HN + 1) * 12;
    if (rew) memcpy(rew, S->crew, N1 * 4);
    if (Ys) {
        if (S->last_ng > 0) memcpy(Ys, S->gYs, (size_t)S->last_ng * NK * 4);
        memcpy(Ys + (size_t)S->last_ng * NK, S->cYs + (size_t)S->last_ng * NK, (N1 - S->last_ng) * NK * 4);
    }
    return 0;
}

static void split_close(struct gmpc *g)
{
    split *S = g->impl;
    if (S) {
        if (S->stats && S->nit) {
            double n = (double)S->nit;
            printf("GMPC_SPLIT plans=%ld iters=%ld ng_final=%d ng_min=%ld ng_max=%ld fixed=%d rg=%.2f rc=%.2f fallbacks=%ld slept_waits=%ld | per iteration ms: "
                   "proxy=%d proxy_enq=%.3f iter=%.3f it0=%.3f itn=%.3f enq=%.3f maps=%.3f cpu=%.3f wait=%.3f upd=%.3f gpu_pre=%.3f gpu_dev=%.3f gpu_ready=%.3f sync=%.3f gpu_idle=%.3f | plan=%.3f\n",
                   S->nplan, S->nit, S->ng, S->ngmin_seen, S->ngmax_seen, S->fixed, S->rg, S->rc, S->nfb, S->nslept + gmpc_gpu_split_nslept(S->gg),
                   S->proxy_on ? S->proxy : -1, S->s_penq / n, S->s_iter / n, S->n_it0 ? S->s_it0 / S->n_it0 : 0, S->n_itn ? S->s_itn / S->n_itn : 0, S->s_enq / n, S->s_maps / n,
                   S->s_cpu / n, S->s_wait / n, S->s_upd / n, S->s_pre / n, S->s_dev / n, S->s_ready / n, S->s_sync / n, S->s_gidle / n,
                   S->s_wall / S->nplan);
            fflush(stdout);
        }
        if (S->proxy_on) { atomic_store(&S->pquit, 1); atomic_fetch_add(&S->pgo, 1); pfutex(&S->pgo, FUTEX_WAKE_PRIVATE, 1); pthread_join(S->pth, NULL); }
        if (S->gg) gmpc_close(S->gg);
        if (S->gc) gmpc_close(S->gc);
        free(S);
    }
    free(g);
}

gmpc *gmpc_split_open(const gmpc_cfg *c)
{
    struct gmpc *g = calloc(1, sizeof *g);
    split *S = calloc(1, sizeof *S);
    g->impl = S; g->plan = split_plan; g->close = split_close; g->last = split_last;
    if (c->model != GMPC_FULL) { fprintf(stderr, "gmpc: split backend: full-order model only\n"); goto fail; }
    if (gmpc_common_init(g, c)) goto fail;
    gmpc_cfg cg = *c, cc = *c;
    cg.backend = GMPC_GPU; cc.backend = GMPC_CPU;
    S->gg = gmpc_gpu_open2(&cg, 1);
    if (!S->gg) goto fail;
    S->gc = gmpc_cpu_open(&cc);
    if (!S->gc) goto fail;
    if (!getenv("GMPC_CPU_SPIN_US")) gmpc_cpu_set_spin(S->gc, 2000);
    gmpc_cpu_split_bufs(S->gc, &S->crew, &S->cYs);
    int N1 = c->nsample + 1, ngr = (N1 + 3) / 4;
    const char *e;
    S->q = (e = getenv("GMPC_SPLIT_Q")) ? atoi(e) : 16;
    if (S->q < 4) S->q = 4;
    S->q = (S->q + 3) / 4 * 4;
    S->ngmax = 4 * (ngr - 1);               /* the CPU keeps at least the last group (it holds the mean sample N) */
    S->alpha = (e = getenv("GMPC_SPLIT_ALPHA")) ? atof(e) : 0.3;
    S->wspin_ms = ((e = getenv("GMPC_SPLIT_SPINWAIT_US")) ? atof(e) : 1000) * 1e-3;
    S->stats = (e = getenv("GMPC_SPLIT_STATS")) && atoi(e);
    if ((e = getenv("GMPC_SPLIT_NG"))) {
        S->fixed = 1;
        S->ng = atoi(e) / 4 * 4;
        if (S->ng < 0) S->ng = 0;
        if (S->ng > S->ngmax) S->ng = S->ngmax;
    } else S->ng = clamp_ng(S, (e = getenv("GMPC_SPLIT_NG0")) ? atof(e) : N1 * 0.5);
    S->ngmin_seen = 1 << 30; S->ngmax_seen = -1;
    if ((e = getenv("GMPC_SPLIT_PROXY")) && *e) {
        S->proxy = atoi(e);
        S->pspin_ns = (long)(((e = getenv("GMPC_SPLIT_PROXY_SPIN_US")) ? atof(e) : 3000) * 1e3);
        S->pfifo = (e = getenv("GMPC_SPLIT_PROXY_FIFO")) ? atoi(e) : 0;
        if (pthread_create(&S->pth, NULL, proxy_main, S)) goto fail;
        S->proxy_on = 1;
    }
    /* vq-integ2: the flag poll spins on the proxy (its own A55, SCHED_OTHER), bounded on the inline master */
    gmpc_gpu_split_wspin(S->gg, S->proxy_on ? -1 : S->wspin_ms);
    return g;
fail:
    split_close(g);
    return NULL;
}
