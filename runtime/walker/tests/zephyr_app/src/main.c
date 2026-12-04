/* Zephyr test of the XPU-RT canonical walker: compiled-in tables (no file I/O), the Zephyr OS layer, the synth and
 * codegen executors. Checks per table: every (entry, epoch) ran, every edge respected (start >= predecessor's end),
 * no gated root released early, synth items exact, codegen outputs equal a serial recomputation, the pool a kernel
 * sees is the entry's team (threads count = width). Prints the trace as XWREC lines and XW_ZEPHYR_TEST PASS|FAIL. */
#include <stdio.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/version.h>

#include "xw.h"
#include "xw_os.h"
#include "xw_exec_codegen.h"
#include "xw_exec_synth.h"

extern const xw_table_desc t_synth_cyclic, t_synth_lanes, t_oneshot, t_codegen;
static int g_fail;

/* ---- in-app trace checks --------------------------------------------------------------------------------------- */
static const xw_rec *find(const xw_table *T, int e, int ep)
{
    for (int h = 0; h < XW_MAXW; h++)
        for (int r = 0; r < T->nrec[h]; r++)
            if (T->rec[h][r].entry == e && T->rec[h][r].epoch == ep) return &T->rec[h][r];
    return NULL;
}
static int g_tcount;
static void check_done(void *c, int t, const xw_table *T)
{
    (void)c;
    const xw_table_desc *D = T->d;
    int missing = 0, order = 0, early = 0, notrun = 0, n = 0;
    int64_t maxlag = 0;
    for (int ep = 0; ep < D->epochs; ep++)
        for (int e = 0; e < D->nent; e++) {
            const xw_rec *r = find(T, e, ep);
            if (!r) { missing++; continue; }
            n++;
            notrun += r->status != 0;
            const xw_entry_desc *x = &D->ent[e];
            for (int p = 0; p < x->npred; p++) {
                const int pe = ep - x->eoff[p];
                if (pe < 0) continue;
                const xw_rec *q = find(T, x->pred[p], pe);
                if (!q || q->en > r->st) order++;
            }
            if (x->root && T->H > 0) {
                const int64_t gate = T->t0 + (int64_t)ep * T->H + T->e[e].start_ns;
                if (r->st < gate) early++;
                else if (r->st - gate > maxlag) maxlag = r->st - gate;
            }
        }
    printf("XWCHECK table=%s records=%d missing=%d order_violations=%d early_releases=%d not_run=%d "
           "max_gate_lag_us=%lld\n", D->path, n, missing, order, early, notrun, (long long)(maxlag / 1000));
    if (missing || order || early || notrun) g_fail++;
#ifdef CONFIG_XW_TEST_PRINT_TRACE
    xw_trace_print(T, g_tcount + t);
#endif
}

/* ---- codegen toy models: "generated" dispatch functions whose kernels split through modelblaster_pool -------------- */
typedef struct modelblaster_pool_state *modelblaster_pool_t;
unsigned modelblaster_pool_get_threads_count(modelblaster_pool_t pool);
void modelblaster_pool_parallelize_1d(modelblaster_pool_t pool, void (*fn)(void *ctx, size_t i), void *ctx,
                                      size_t range, unsigned flags);
#define TOY_N 256
typedef struct {
    void *pool;
    int buf_set, width_ok, width_bad;
    uint32_t x[TOY_N];
    int k;                              /* the dispatch being run */
    int jobs;
} toy_state;
static void k_step(void *c_, size_t i)
{
    toy_state *s = c_;
    s->x[i] = s->x[i] * 2654435761u + (uint32_t)s->k * 40503u + (uint32_t)i;
}
static void k_step_rev(void *c_, size_t i)  /* impl 1: the same arithmetic, other index order inside a slice */
{
    toy_state *s = c_;
    const size_t j = TOY_N - 1 - i;
    s->x[j] = s->x[j] * 2654435761u + (uint32_t)s->k * 40503u + (uint32_t)j;
}
#define TOY_FN(K)                                                                                             \
    static void toy_d##K(void *st)                                                                            \
    {                                                                                                         \
        toy_state *s = st;                                                                                    \
        s->k = K;                                                                                             \
        modelblaster_pool_parallelize_1d((modelblaster_pool_t)s->pool, k_step, s, TOY_N, 0);                 \
    }                                                                                                         \
    static void toy_r##K(void *st)                                                                            \
    {                                                                                                         \
        toy_state *s = st;                                                                                    \
        s->k = K;                                                                                             \
        modelblaster_pool_parallelize_1d((modelblaster_pool_t)s->pool, k_step_rev, s, TOY_N, 0);             \
    }
TOY_FN(0) TOY_FN(1) TOY_FN(2) TOY_FN(3) TOY_FN(4) TOY_FN(5) TOY_FN(6) TOY_FN(7)
static const xw_cg_fn toy_fns[8] = {toy_d0, toy_d1, toy_d2, toy_d3, toy_d4, toy_d5, toy_d6, toy_d7};
static const xw_cg_fn toy_rfns[8] = {toy_r0, toy_r1, toy_r2, toy_r3, toy_r4, toy_r5, toy_r6, toy_r7};
static toy_state st_toy, st_toy2, st_toy3;
static void toy_bind(void *st, void *pool, const xw_call *c)
{
    toy_state *s = st;
    s->pool = pool;
    s->buf_set = c->inst % 1;
    /* the pool a kernel sees is the entry's team */
    const unsigned w = modelblaster_pool_get_threads_count((modelblaster_pool_t)pool);
    if ((int)w == xw_team_size(c->team)) s->width_ok++;
    else s->width_bad++;
}
static void toy_begin(void *st, const xw_call *c)
{
    (void)c;
    toy_state *s = st;
    for (int i = 0; i < TOY_N; i++) s->x[i] = (uint32_t)i;
    s->jobs++;
}
static uint32_t toy_expect(int nunits, int i)
{
    uint32_t v = (uint32_t)i;
    for (int k = 0; k < nunits; k++) v = v * 2654435761u + (uint32_t)k * 40503u + (uint32_t)i;
    return v;
}

int main(void)
{
    printf("XW_ZEPHYR_TEST start: Zephyr %s, %d CPUs, tick %d Hz, cycle %u Hz\n", KERNEL_VERSION_STRING,
           CONFIG_MP_MAX_NUM_CPUS, CONFIG_SYS_CLOCK_TICKS_PER_SEC, (unsigned)sys_clock_hw_cycles_per_sec());
    xw_platform pf;
    xw_platform_flat(&pf);
    xw_config cfg;
    xw_config_default(&cfg);
    cfg.fifo = 1;                       /* priorities on: walkers 1, lanes 2, watchdog 11 (Zephyr preemptible map) */
    cfg.grace_s = 30.0;
    cfg.kill_after_ns = 60000000000LL;
    xw_hooks hk = {.table_done = check_done};

    /* 1. synth: static-cyclic gated, S8 lanes, one-shot */
    static xw_synth S;
    xw_synth_init(&S);
    xw_synth_add(&S, "sa", 8, 400);
    xw_synth_add(&S, "sb", 6, 2000);
    xw_synth_add(&S, "sc", 4, 6000);
    xw_exec ex;
    xw_synth_exec(&S, &ex);
    /* the lane table repeated CONFIG_XW_TEST_LANE_REPEAT times (C635 wake classification sample) */
#ifndef CONFIG_XW_TEST_LANE_REPEAT
#define CONFIG_XW_TEST_LANE_REPEAT 1
#endif
    enum { NT = 2 + CONFIG_XW_TEST_LANE_REPEAT };
    const xw_table_desc *sd[NT];
    sd[0] = &t_synth_cyclic;
    for (int i = 0; i < CONFIG_XW_TEST_LANE_REPEAT; i++) sd[1 + i] = &t_synth_lanes;
    sd[NT - 1] = &t_oneshot;
    xw_table *st[NT];
    for (int i = 0; i < NT; i++)
        if (!(st[i] = xw_table_bind(sd[i], &ex, &pf, &cfg))) { printf("bind %d failed\n", i); g_fail++; }
    if (!g_fail && xw_run(st, NT, &ex, &pf, &cfg, &hk)) g_fail++;
    for (int i = 0; i < S.n; i++)
        if (S.m[i].bad) g_fail++;
    g_tcount = NT;

    /* 2. codegen: toy models, MMTABLE 3 impl per entry (toy: impl 0 / 1 alternating per job) */
    static const xw_cg_model cgm[3] = {
        {.name = "toy", .n_units = 8, .n_impls = 2, .fns = {toy_fns, toy_rfns}, .state = &st_toy, .bind = toy_bind,
         .job_begin = toy_begin, .fence = 1},
        {.name = "toy2", .n_units = 6, .n_impls = 1, .fns = {toy_fns}, .state = &st_toy2, .bind = toy_bind,
         .job_begin = toy_begin},
        {.name = "toy3", .n_units = 4, .n_impls = 1, .fns = {toy_rfns}, .state = &st_toy3, .bind = toy_bind,
         .job_begin = toy_begin},
    };
    static xw_codegen cg = {3, cgm};
    xw_exec cex;
    xw_codegen_exec(&cg, &cex);
    xw_table *ct = xw_table_bind(&t_codegen, &cex, &pf, &cfg);
    if (!ct) { printf("bind codegen failed\n"); g_fail++; }
    else if (xw_run(&ct, 1, &cex, &pf, &cfg, &hk)) g_fail++;
    const toy_state *ts[3] = {&st_toy, &st_toy2, &st_toy3};
    const int nu[3] = {8, 6, 4};
    for (int m = 0; m < 3; m++) {
        int bad = 0;
        for (int i = 0; i < TOY_N; i++) bad += ts[m]->x[i] != toy_expect(nu[m], i);
        printf("CODEGEN %s jobs=%d output_mismatches=%d pool_width_ok=%d pool_width_bad=%d\n", cgm[m].name,
               ts[m]->jobs, bad, ts[m]->width_ok, ts[m]->width_bad);
        if (bad || ts[m]->width_bad || !ts[m]->jobs) g_fail++;
    }
    /* 3. a table the executor must refuse: impl 1 on a model with one implementation */
    static xw_entry_desc bad_e[1] = {{.id = 0, .node = 0, .job = 0, .u0 = 0, .u1 = 2, .root = 1, .ncpu = 1, .impl = 1,
                                      .cpus = {0}}};
    static const int32_t bad_l[1] = {0};
    static const xw_list_desc bad_lists[1] = {{0, 1, bad_l}};
    static const xw_node_desc bad_n[1] = {{"n", "toy2", 10, 10, 0}};
    static const xw_table_desc bad_t = {.path = "bad_impl", .version = 3, .hyper_ms = 10, .epochs = 1, .nnodes = 1,
                                        .njobs = 1, .nent = 1, .nlists = 1, .nodes = bad_n, .ent = bad_e,
                                        .lists = bad_lists};
    if (xw_table_bind(&bad_t, &cex, &pf, &cfg)) { printf("bad impl table accepted\n"); g_fail++; }
    printf("XW_ZEPHYR_TEST %s fails=%d\n", g_fail ? "FAIL" : "PASS", g_fail);
#ifdef CONFIG_XW_TEST_HTIF_EXIT
    xw_os_abort(g_fail ? 1 : 0);
#endif
    return 0;
}
