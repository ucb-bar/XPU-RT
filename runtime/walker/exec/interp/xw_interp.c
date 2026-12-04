/* xw_interp.c -- the plan-interpreter executor of the XPU-RT canonical walker, and the interpreter's `mm` command.
 *
 * The ModelBlaster plan interpreter runs packed IR plans at run time (as opposed to the codegen executor, which runs
 * generated per-dispatch functions). This file is linked into the interpreter binary in place of its legacy mm walker:
 * it provides mbpi_mm_main and the team hooks the interpreter calls (mbpi_team_size / mbpi_team_parallel /
 * mbpi_team_static), with the walker itself in xw_core.c. Against ModelBlaster trees from before the rename the same
 * source builds through xw_interp_mb.h's name map (the Makefile detects the layout).
 * The model half is the legacy interpreter walker's (ModelBlaster e108f141: IR graphs, VENTUNO QNN / HTP / Adreno / ORT units, synthetic
 * units) plus the vsros-a9-k3-dc16 additions (d31ce30d dc lines and MMTABLE 3 IMPL, 82e6b46c --dc-mix, e2832c14 args
 * lines, --poison), and k3-kern-m5 6399b9c9 (plane writes off for two-kind models, MMPW, dcskip cuts). The dc additions
 * use symbols that only k3_dconv builds of the interpreter have (k3_dc, k3_dc_ops, k3_dc_span, k3_s8_pw, k3_dc_pw);
 * they are weak here, so the same source builds against either ModelBlaster and refuses a dc line where they are
 * missing.
 *
 *   xw_interp_<target> mm --models MODELS.txt --tables T1.txt[,T2.txt...] --out OUTPREFIX [--fifo PRIO] [--shed 0|1]
 *           [--spin-us 20] [--team-spin-us 200] [--grace-s 5] [--optime] [--units] [--platform k3|vq] ...
 *
 * Models file and table format: as the legacy interpreter walker (see runtime/walker/DESIGN.md); every flag of the legacy interpreter walker is accepted with the same
 * meaning, and the outputs (OUTPREFIX.<i>.csv, .stat0/.stat1, RESULT / MMSTAT / MMMODEL / OPTIME lines, --dump files)
 * have the same format. The old binary names stay valid for one release as symlinks (MIGRATION.md).
 */
#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "xw_serve_proto.h"
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#endif

#include "xw_interp_mb.h"       /* the plan interpreter API (mb_interp.h, or an unrenamed tree via a name map) */
#include "xw.h"
#include "xw_os.h"
#include "mb_placement.h"
#ifdef XK_QNN
#include "xk_qnn.h"
#endif
#ifdef XK_HTP
#include "htp.h"                    /* harness_hexagon: ModelBlaster kernels on the v75 NPU (htp kind) */
#endif
#ifdef XK_AOCL
#include "xk_aocl.h"                /* harness_adreno: ModelBlaster kernels on the Adreno 623 (aocl kind) */
#endif

#define MM_MAXH XW_MAXH
#define MM_MAXQ 16
enum { KIND_HTP = 2, KIND_GPU = 3 };
static xw_platform g_pf;            /* --platform k3 (default) | vq */
static char kind_letter(int k) { return g_pf.letter[k]; }
#define MM_MAXM 32
#define MM_MAXPRED 6

/* ---- time and futex: the walker OS layer (xw_os.h) --------------------------------------------------- */
static inline int64_t mm_now(void) { return xw_os_now_ns(); }
static inline void cpu_relax(void) { xw_os_relax(); }
static int fx_wait(_Atomic uint32_t *w, uint32_t v, int64_t timeout_ns) { return xw_os_wait32(w, v, timeout_ns) < 0 ? -1 : 0; }
static void fx_wake(_Atomic uint32_t *w) { xw_os_wake32(w); }
static inline void rt_breath(void) { xw_breath(); }

/* ---- models --------------------------------------------------------------------------------------- */
enum { MT_RUN, MT_DDPM, MT_CHUNK, MT_SYNTH, MT_QRUN, MT_QDDPM, MT_QSEQ, MT_HRUN, MT_GRUN, MT_ORT };
enum { U_OP, U_GLUE, U_SYNTH, U_QNN, U_XOP, U_ORT };
enum { GL_RUN_IN, GL_DD_INIT, GL_DD_PRE, GL_DD_POST, GL_CH_VIN, GL_CH_PIN, GL_CH_SINIT, GL_CH_SPRE, GL_CH_SPOST, GL_Q_IN,
       GL_X_IN };
/* A9 (vsros sweep, 2026-11-29): own-kernel accelerator kinds. `model NAME hrun PLAN_PREFIX INPUT.bin` = the plan on the
 * htp kind (v75 NPU, harness_hexagon), `model NAME grun PLAN_PREFIX INPUT.bin` = the plan on the aocl kind (Adreno
 * OpenCL, harness_adreno). Units: the input glue, then one U_XOP per IR op; an entry's contiguous op units are issued as
 * one range (htp_enqueue_ops + htp_finish: one dspqueue message per run of NPU ops; xk_aocl_exec_ops), so a table may
 * cut a job at any op boundary of the accelerator plan. The NPU is one device: every htp model goes to one lane. */
typedef struct { uint8_t type, graph; int16_t arg; int32_t op; } mm_unit;
typedef struct {
    char name[32];
    int type, attn, rowq, ng;
    int dc;                         /* A43a: --dc mode of the A100 copy (0 = default path) */
    char xcopies[8];                /* A43d: copies the args line applies to (X, A, D, *) */
    int xargc;                      /* A43d: per-model executor flags (args line) */
    char *xargv[64];
    char dc_ops[512];               /* A43a: --dc-ops list for that copy ("" = every eligible chain) */
    int kinds_used;                 /* (k3_m5) bit k: some table entry runs this model on CPU kind k */
    mbpi_graph g[3][3];               /* [graph][copy]: 0 = kind 0 (X100 / A78), 1 = kind 1 (A100 / A55), 2 = A100 dc
                                       (--dc-mix only); all share [.][0]'s tensors */
    mbpi_op *ops0[3];                 /* the unprepared op arrays (copied for the other copies) */
    int prepared[3];
    mbpi_rowinv *ri[3];               /* ddpm: loop-invariant rows per prepared copy (rowinv.c, --ddpm-hoist 1) */
    mm_unit *u;
    int nu;
    uint8_t *unsafe;                /* unsafe[u]: a cut before unit u splits a fused chain of some prepared copy */
    uint64_t *optime[3];            /* --optime: ns per unit, per copy (accelerator models: kind & 1) */
    uint32_t *opcount[3];
    /* inputs and host state */
    uint8_t *in;                    /* run: first input record; chunk: first observation record */
    float *win, *temb, *x;
    double *sch;
    int steps;
    size_t n, nc, ne, pix, lang, state, noise;
    int synth_work;                 /* synth: LCG steps per item; 64 items per unit, split over the team */
    uint64_t *synth_out;
    _Atomic long synth_bad;
    /* QNN models: graphs (segments), host buffers by tensor name, staged inputs, DDPM pointers */
    int qkind, nq, nbuf, nstage;
    void *ort;                 /* model NAME ort ONNX INPUT.raw (vsros A10): ONNX Runtime CPU session */
#ifdef XK_QNN
    xk_qnn_graph *qg[MM_MAXQ];
#endif
    char *bname[64];
    void *bptr[64];
    size_t bsz[64];
    void *stage_dst[8], *stage_src[8];
    size_t stage_n[8];
    float *qx, *qt, *qc, *qeps;
    uint64_t nexec;
    void *xg;                       /* hrun: htp_graph *, grun: xk_aocl_graph * */
    int xn_in, xn_out;
    size_t xin_b[8], xout_b[8];
} mm_model;
static mm_model g_models[MM_MAXM];
static int g_htp_share;             /* A9: an htp model shares the NPU lane with a QNN HTP context of the same process */
static int g_fifo;                  /* --fifo (set in mbpi_mm_main; declared here for the htp fallback thread) */
static int g_nmodels;
static int g_dc_mix;                /* --dc-mix 1 (A43c): third copy per dc model, int8 / dc hand-offs allowed */
static int g_cli_argc;              /* the command line, for per-model args (A43d) */
static char **g_cli_argv;
static int g_poison;                /* --poison 1 (test only): every job of a run model starts with its intermediate
                                       buffers filled with 0xff (NaN / -1), so a read of a tensor no entry wrote shows */
/* k3_dconv symbols (weak: absent from interpreter builds without the direct-conv kernels) */
extern int k3_dc __attribute__((weak));
extern const char *k3_dc_ops __attribute__((weak));
extern int k3_dc_span(const mbpi_graph *, int, int *, int *) __attribute__((weak));
static int have_dc(void) { return &k3_dc != NULL && &k3_dc_ops != NULL && k3_dc_span != NULL; }
/* k3_m5 producer-side plane writes (static int8 / dc 16; weak: absent before k3-kern-m5) */
extern int k3_s8_pw __attribute__((weak)), k3_dc_pw __attribute__((weak));

static size_t tb(mbpi_graph *g, int id) { return (size_t)g->t[id].nelem * mbpi_esz(g->t[id].dtype); }

static void load_prefix(mbpi_graph *g, const char *pfx)
{
    char p[3][512];
    snprintf(p[0], 512, "%s.plan", pfx);
    snprintf(p[1], 512, "%s.wblob", pfx);
    snprintf(p[2], 512, "%s.cblob", pfx);
    mbpi_load_graph(g, p[0], p[1], p[2]);
}

static void add_unit(mm_model *m, int type, int graph, int op, int arg)
{
    m->u = realloc(m->u, sizeof(mm_unit) * (size_t)(m->nu + 1));
    m->u[m->nu++] = (mm_unit){(uint8_t)type, (uint8_t)graph, (int16_t)arg, op};
}
static void add_graph_ops(mm_model *m, int gi)
{
    for (int i = 0; i < m->g[gi][0].n_ops; i++) add_unit(m, U_OP, gi, i, 0);
}

static void build_program(mm_model *m)
{
    if (m->type == MT_RUN) {
        add_unit(m, U_GLUE, 0, 0, GL_RUN_IN);
        add_graph_ops(m, 0);
    } else if (m->type == MT_DDPM) {
        add_unit(m, U_GLUE, 0, 0, GL_DD_INIT);
        for (int s = 0; s < m->steps; s++) {
            add_unit(m, U_GLUE, 0, s, GL_DD_PRE);
            add_graph_ops(m, 0);
            add_unit(m, U_GLUE, 0, s, GL_DD_POST);
        }
    } else {
        add_unit(m, U_GLUE, 0, 0, GL_CH_VIN);
        add_graph_ops(m, 0);
        add_unit(m, U_GLUE, 1, 0, GL_CH_PIN);
        add_graph_ops(m, 1);
        add_unit(m, U_GLUE, 2, 0, GL_CH_SINIT);
        for (int s = 0; s < m->steps; s++) {
            add_unit(m, U_GLUE, 2, s, GL_CH_SPRE);
            add_graph_ops(m, 2);
            add_unit(m, U_GLUE, 2, s, GL_CH_SPOST);
        }
    }
}

/* the glue of the interpreter's drivers (cmd_run / ddpm_job / chunk_job), same arithmetic */
static void run_glue(mm_model *m, int id, int s)
{
    mbpi_graph *G = &m->g[0][0];
    switch (id) {
    case GL_RUN_IN: {
        if (g_poison)
            for (int i = 0; i < G->n_tensors; i++)
                if (G->t[i].kind == TK_BUF && G->t[i].data) memset(G->t[i].data, 0xff, tb(G, i));
        const uint8_t *src = m->in;
        for (int i = 0; i < G->n_in; i++) {
            memcpy(G->t[G->inputs[i]].data, src, tb(G, G->inputs[i]));
            src += tb(G, G->inputs[i]);
        }
        break;
    }
    case GL_DD_INIT:
        memcpy(m->type == MT_QDDPM ? (void *)m->qc : G->t[G->inputs[2]].data, m->win, m->nc * 4);
        memcpy(m->x, m->win + m->nc, m->n * 4);
        break;
    case GL_Q_IN:
        for (int i = 0; i < m->nstage; i++) memcpy(m->stage_dst[i], m->stage_src[i], m->stage_n[i]);
        break;
    case GL_X_IN: {
        const uint8_t *src = m->in;
        for (int i = 0; i < m->xn_in; i++) {
#ifdef XK_HTP
            if (m->type == MT_HRUN) htp_set_input((htp_graph *)m->xg, i, src);
#endif
#ifdef XK_AOCL
            if (m->type == MT_GRUN) xk_aocl_set_input((xk_aocl_graph *)m->xg, i, src);
#endif
            src += m->xin_b[i];
        }
        break;
    }
    case GL_DD_PRE: {
        const double *cc = m->sch + s * 6;
        /* steps after the first of a job skip the cond-only ops / shorten row ops (byte-identical, as cmd_ddpm);
         * both kinds' op arrays, so a job on either cluster sees the same state; step 0 restores the full ops */
        if (m->type == MT_QDDPM) {
            memcpy(m->qx, m->x, m->n * 4);
            memcpy(m->qt, m->temb + (size_t)cc[0] * m->ne, m->ne * 4);
            break;
        }
        for (int k = 0; k < 3; k++)
            if (m->ri[k]) mbpi_rowinv_apply(&m->g[0][k], m->ri[k], s > 0);
        memcpy(G->t[G->inputs[0]].data, m->x, m->n * 4);
        memcpy(G->t[G->inputs[1]].data, m->temb + (size_t)cc[0] * m->ne, m->ne * 4);
        break;
    }
    case GL_DD_POST: {
        const double *cc = m->sch + s * 6;
        const float *eps = m->type == MT_QDDPM ? m->qeps : (const float *)G->t[G->outputs[0]].data, *nz = m->win + m->nc + m->n + (size_t)s * m->n;
        for (size_t i = 0; i < m->n; i++) {
            float x0 = (m->x[i] - (float)cc[1] * eps[i]) / (float)cc[2];
            x0 = x0 < -1.0f ? -1.0f : (x0 > 1.0f ? 1.0f : x0);
            float mm = (float)cc[3] * x0 + (float)cc[4] * m->x[i];
            if (cc[5] > 0) mm = mm + (float)cc[5] * nz[i];
            m->x[i] = mm;
        }
        break;
    }
    case GL_CH_VIN:
        memcpy(G->t[G->inputs[0]].data, m->in, m->pix);
        break;
    case GL_CH_PIN: {
        mbpi_graph *V = &m->g[0][0], *P = &m->g[1][0];
        memcpy(P->t[P->inputs[0]].data, V->t[V->outputs[0]].data, tb(V, V->outputs[0]));
        memcpy(P->t[P->inputs[1]].data, m->in + m->pix, m->lang);
        memcpy(P->t[P->inputs[2]].data, m->in + m->pix + m->lang, m->state);
        break;
    }
    case GL_CH_SINIT: {
        mbpi_graph *P = &m->g[1][0], *S = &m->g[2][0];
        memcpy(S->t[S->inputs[0]].data, P->t[P->outputs[0]].data, tb(P, P->outputs[0]));
        memcpy(m->x, m->in + m->pix + m->lang + m->state, m->noise);
        break;
    }
    case GL_CH_SPRE: {
        mbpi_graph *S = &m->g[2][0];
        memcpy(S->t[S->inputs[1]].data, m->x, m->noise);
        memcpy(S->t[S->inputs[2]].data, m->temb + (size_t)s * (tb(S, S->inputs[2]) / 4), tb(S, S->inputs[2]));
        break;
    }
    case GL_CH_SPOST: {
        mbpi_graph *S = &m->g[2][0];
        const float *v = S->t[S->outputs[0]].data;
        const float dt = -1.0f / m->steps;
        for (size_t i = 0; i < m->noise / 4; i++) m->x[i] = m->x[i] + dt * v[i];
        break;
    }
    }
}

/* synthetic unit (host tests of the walker and teams): 64 items, item i = work LCG steps seeded by (unit, i) */
static uint64_t lcg(uint64_t x, int n)
{
    for (int k = 0; k < n; k++) x = x * 6364136223846793005ull + 1442695040888963407ull;
    return x;
}
typedef struct { mm_model *m; int u; } synth_ctx;
static void synth_range(void *c_, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    synth_ctx *c = c_;
    for (int64_t i = i0; i < i1; i++) c->m->synth_out[i] = lcg((uint64_t)c->u * 1000003u + (uint64_t)i, c->m->synth_work);
}
static void run_synth(mm_model *m, int u)
{
    synth_ctx c = {m, u};
    memset(m->synth_out, 0, 64 * 8);
    mbpi_parallel(64, 1, synth_range, &c);
    long bad = 0;
    for (int i = 0; i < 64; i++) bad += m->synth_out[i] != lcg((uint64_t)u * 1000003u + (uint64_t)i, m->synth_work);
    if (bad) atomic_fetch_add(&m->synth_bad, bad);
}

static int g_optime;
static void run_qnn(mm_model *m, int gi)
{
#ifdef XK_QNN
    if (xk_qnn_exec(m->qg[gi])) { fprintf(stderr, "k3mm: %s segment %d failed\n", m->name, gi); _exit(5); }
    m->nexec++;
#else
    (void)m; (void)gi;
#endif
}
#ifdef XK_HTP
/* A12 (vsros): the htp plan's CPU-fallback ops may run on a fallback thread pinned to --htp-fb-cpu F instead of inline
 * on the lane's proxy thread. The proxy hands one op range over and waits (the ops are sequential with the NPU ranges
 * around them, so this moves where they run, not how much runs in parallel). F = -1 (default): inline. */
static int g_fb_cpu = -1;
static _Atomic uint32_t g_fb_req, g_fb_done;
static htp_graph *g_fb_g;
static int g_fb_i0, g_fb_i1;
static void *fb_thread(void *arg)
{
    (void)arg;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(g_fb_cpu, &cs);
    if (pthread_setaffinity_np(pthread_self(), sizeof cs, &cs)) { fprintf(stderr, "k3mm: fallback thread: cannot pin to %d\n", g_fb_cpu); _exit(4); }
    if (g_fifo > 0) { struct sched_param sp = {.sched_priority = g_fifo}; pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp); }
    uint32_t seen = 0;
    for (;;) {
        uint32_t r;
        const int64_t t0 = mm_now();
        while ((r = atomic_load_explicit(&g_fb_req, memory_order_acquire)) == seen) {
            if (mm_now() - t0 < 50000) { cpu_relax(); continue; }
            fx_wait(&g_fb_req, seen, 2000000);
        }
        seen = r;
        for (int i = g_fb_i0; i < g_fb_i1; i++)
            if (g_fb_g->g.ops[i].kind != K_VIEW) mbpi_ref_run(&g_fb_g->g, &g_fb_g->g.ops[i]);
        atomic_store_explicit(&g_fb_done, r, memory_order_release);
        fx_wake(&g_fb_done);
    }
    return NULL;
}
static void fb_run(htp_graph *G, int i0, int i1)
{
    g_fb_g = G; g_fb_i0 = i0; g_fb_i1 = i1;
    const uint32_t r = atomic_load_explicit(&g_fb_req, memory_order_relaxed) + 1;
    atomic_store_explicit(&g_fb_req, r, memory_order_release);
    fx_wake(&g_fb_req);
    const int64_t t0 = mm_now();
    while (atomic_load_explicit(&g_fb_done, memory_order_acquire) != r) {
        if (mm_now() - t0 < 50000) { cpu_relax(); continue; }
        fx_wait(&g_fb_done, atomic_load(&g_fb_done), 2000000);
    }
}
#endif
static void run_xops(mm_model *m, int i0, int i1)
{
#ifdef XK_HTP
    if (m->type == MT_HRUN) {
        htp_graph *G = (htp_graph *)m->xg;
        if (g_fb_cpu < 0) { htp_enqueue_ops(G, i0, i1); htp_finish(); }
        else
            for (int i = i0; i < i1;) {
                int j = i + 1;
                const int npu = !!G->oi[i].npu;      /* NPU ranges as htp_enqueue_ops forms them (npu 1 or 2) */
                while (j < i1 && !!G->oi[j].npu == npu) j++;
                if (npu) { htp_enqueue_ops(G, i, j); htp_finish(); }
                else fb_run(G, i, j);
                i = j;
            }
    }
#endif
#ifdef XK_AOCL
    if (m->type == MT_GRUN) xk_aocl_exec_ops((xk_aocl_graph *)m->xg, i0, i1);
#endif
    (void)m; (void)i0; (void)i1;
    m->nexec++;
}
#ifdef XK_ORT
#include "xk_ort.h"
#endif
static void run_ort(mm_model *m)
{
#ifdef XK_ORT
    if (xk_ort_exec((xk_ort *)m->ort)) { fprintf(stderr, "k3mm: %s ORT run failed\n", m->name); _exit(5); }
    m->nexec++;
#else
    (void)m;
#endif
}
static void run_units(mm_model *m, int kind, int u0, int u1)
{
    if (m->type == MT_HRUN || m->type == MT_GRUN) {       /* coalesce contiguous op units into one device range */
        for (int u = u0; u < u1;) {
            const uint64_t t0 = g_optime ? mbpi_now_ns() : 0;
            int v = u + 1;
            if (m->u[u].type == U_XOP) {
                while (v < u1 && m->u[v].type == U_XOP && m->u[v].op == m->u[v - 1].op + 1) v++;
                run_xops(m, m->u[u].op, m->u[v - 1].op + 1);
            } else run_glue(m, m->u[u].arg, m->u[u].op);
            if (g_optime) {           /* a coalesced range is charged to its first unit */
                m->optime[kind & 1][u] += mbpi_now_ns() - t0;
                m->opcount[kind & 1][u]++;
            }
            u = v;
        }
        return;
    }
    for (int u = u0; u < u1; u++) {
        const mm_unit *x = &m->u[u];
        if (g_optime) {
            const uint64_t t0 = mbpi_now_ns();
            if (x->type == U_OP) mbpi_run_ops(&m->g[x->graph][kind], x->op, x->op + 1);
            else if (x->type == U_QNN) run_qnn(m, x->graph);
            else if (x->type == U_ORT) run_ort(m);
            else if (x->type == U_SYNTH) run_synth(m, u);
            else run_glue(m, x->arg, x->op);
            m->optime[m->qkind ? (kind & 1) : kind][u] += mbpi_now_ns() - t0;
            m->opcount[m->qkind ? (kind & 1) : kind][u]++;
            continue;
        }
        if (x->type == U_OP) mbpi_run_ops(&m->g[x->graph][kind], x->op, x->op + 1);
        else if (x->type == U_QNN) run_qnn(m, x->graph);
        else if (x->type == U_ORT) run_ort(m);
        else if (x->type == U_SYNTH) run_synth(m, u);
        else run_glue(m, x->arg, x->op);
        rt_breath();
    }
}

#ifdef XK_QNN
static xk_qnn_be *g_qbe[2];          /* 0 = HTP, 1 = GPU */
static const char *g_qperf = "burst";
static int g_qpoll = 9999;
static void *qbuf(mm_model *m, const char *name, size_t n)
{
    for (int i = 0; i < m->nbuf; i++)
        if (!strcmp(m->bname[i], name)) {
            if (m->bsz[i] != n) { fprintf(stderr, "k3mm: %s tensor %s size %zu vs %zu\n", m->name, name, m->bsz[i], n); exit(2); }
            return m->bptr[i];
        }
    if (m->nbuf == 64) { fprintf(stderr, "k3mm: %s: too many tensors\n", m->name); exit(2); }
    m->bname[m->nbuf] = strdup(name);
    m->bsz[m->nbuf] = n;
    m->bptr[m->nbuf] = aligned_alloc(64, (n + 63) & ~(size_t)63);
    memset(m->bptr[m->nbuf], 0, n);
    return m->bptr[m->nbuf++];
}
/* load the comma-separated contexts; shared: bind IO by name to the model's host buffers (else every segment its own) */
static void qload(mm_model *m, const char *be, int prio, const char *list, int shared)
{
    const int bi = !strcmp(be, "gpu");
    m->qkind = bi ? KIND_GPU : KIND_HTP;
    if (!g_qbe[bi]) {
        g_qbe[bi] = xk_qnn_open(bi ? "libQnnGpu.so" : "libQnnHtp.so", g_qperf, g_qpoll);
        if (!g_qbe[bi]) { fprintf(stderr, "k3mm: QNN backend %s unavailable\n", be); exit(2); }
    }
    char buf[4096];
    snprintf(buf, sizeof buf, "%s", list);
    for (char *sv, *c = strtok_r(buf, ",", &sv); c; c = strtok_r(NULL, ",", &sv)) {
        if (m->nq == MM_MAXQ) { fprintf(stderr, "k3mm: too many segments\n"); exit(2); }
        xk_qnn_graph *g = xk_qnn_load(g_qbe[bi], c, prio);
        if (!g) exit(2);
        for (int o = 0; o < 2; o++)
            for (int i = 0; i < xk_qnn_nio(g, o); i++) {
                if (!shared) continue;
                xk_qnn_bind(g, o, i, qbuf(m, xk_qnn_io_name(g, o, i), xk_qnn_io_bytes(g, o, i)));
            }
        xk_qnn_bind_rest(g);
        printf("QNNSEG %s %d %s graph=%s load_ms=%.1f in=%d out=%d prio=%d\n", m->name, m->nq, be, xk_qnn_graph_name(g),
               xk_qnn_load_ms(g), xk_qnn_nio(g, 0), xk_qnn_nio(g, 1), prio);
        m->qg[m->nq++] = g;
    }
}
static float *qnamed(mm_model *m, int gi, int out, const char *name)
{
    const int i = xk_qnn_io_index(m->qg[gi], out, name);
    if (i < 0) { fprintf(stderr, "k3mm: %s: no tensor %s\n", m->name, name); exit(2); }
    return xk_qnn_buf(m->qg[gi], out, i);
}
#endif
static void add_unit(mm_model *m, int type, int graph, int op, int arg);
static void load_model(const char *line)
{
    mm_model *m = &g_models[g_nmodels];
    char ty[16], a[6][512];
    int steps = 5;
    memset(a, 0, sizeof a);
    int n = sscanf(line, "model %31s %15s %d %d %511s %511s %511s %511s %511s %511s %d", m->name, ty, &m->attn,
                   &m->rowq, a[0], a[1], a[2], a[3], a[4], a[5], &steps);
    if (n < 6 && !(n >= 2 && (ty[0] == 'q' || !strcmp(ty, "hrun") || !strcmp(ty, "grun") || !strcmp(ty, "ort")))) { fprintf(stderr, "k3mm: bad model line: %s\n", line); exit(2); }
    int64_t sz;
    if (!strcmp(ty, "run")) {
        m->type = MT_RUN;
        m->ng = 1;
        load_prefix(&m->g[0][0], a[0]);
        m->in = mbpi_read_file(a[1], &sz);
    } else if (!strcmp(ty, "ddpm")) {
        m->type = MT_DDPM;
        m->ng = 1;
        load_prefix(&m->g[0][0], a[0]);
        int64_t sb, tbz;
        m->win = mbpi_read_file(a[1], &sz);
        m->sch = mbpi_read_file(a[2], &sb);
        m->temb = mbpi_read_file(a[3], &tbz);
        mbpi_graph *G = &m->g[0][0];
        m->steps = (int)(sb / (6 * 8));
        m->n = (size_t)G->t[G->inputs[0]].nelem;
        m->nc = (size_t)G->t[G->inputs[2]].nelem;
        m->ne = (size_t)G->t[G->inputs[1]].nelem;
        m->x = malloc(m->n * 4);
    } else if (!strcmp(ty, "chunk")) {
        m->type = MT_CHUNK;
        m->ng = 3;
        for (int i = 0; i < 3; i++) load_prefix(&m->g[i][0], a[i]);
        int64_t tbz;
        m->in = mbpi_read_file(a[3], &sz);
        m->temb = mbpi_read_file(a[4], &tbz);
        m->steps = n >= 11 ? steps : 5;
        mbpi_graph *V = &m->g[0][0], *P = &m->g[1][0], *S = &m->g[2][0];
        m->pix = tb(V, V->inputs[0]);
        m->lang = tb(P, P->inputs[1]);
        m->state = tb(P, P->inputs[2]);
        m->noise = tb(S, S->inputs[1]);
        m->x = malloc(m->noise);
    } else if (!strncmp(ty, "q", 1)) {
#ifdef XK_QNN
        /* model NAME qTYPE BE PRIO A0 A1 ...: re-scan with the QNN field layout */
        char be[16];
        int prio;
        memset(a, 0, sizeof a);
        int nq = sscanf(line, "model %31s %15s %15s %d %511s %511s %511s %511s", m->name, ty, be, &prio, a[0], a[1], a[2],
                        a[3]);
        if (nq < 6) { fprintf(stderr, "k3mm: bad QNN model line: %s\n", line); exit(2); }
        m->ng = 0;
        if (!strcmp(ty, "qrun")) {
            m->type = MT_QRUN;
            qload(m, be, prio, a[0], 1);
            add_unit(m, U_GLUE, 0, 0, GL_Q_IN);
            for (int i = 0; i < m->nq; i++) add_unit(m, U_QNN, i, 0, 0);
            FILE *f = fopen(a[1], "r");
            char tok[1024];
            while (f && fscanf(f, "%1023s", tok) == 1) {
                char *e = strstr(tok, ":=");
                if (!e) continue;
                *e = 0;
                int64_t sz2;
                void *src = mbpi_read_file(e + 2, &sz2);
                int bi2 = -1;      /* the model's host buffer of that tensor (any segment's input) */
                for (int q = 0; q < m->nbuf; q++)
                    if (!strcmp(m->bname[q], tok)) bi2 = q;
                if (bi2 < 0 || (size_t)sz2 != m->bsz[bi2] || m->nstage == 8) {
                    fprintf(stderr, "k3mm: %s: input %s missing or wrong size\n", m->name, tok);
                    exit(2);
                }
                m->stage_dst[m->nstage] = m->bptr[bi2];
                m->stage_src[m->nstage] = src;
                m->stage_n[m->nstage++] = (size_t)sz2;
            }
            if (f) fclose(f);
        } else if (!strcmp(ty, "qddpm")) {
            m->type = MT_QDDPM;
            qload(m, be, prio, a[0], 1);
            int64_t sb, tbz;
            m->win = mbpi_read_file(a[1], &sz);
            m->sch = mbpi_read_file(a[2], &sb);
            m->temb = mbpi_read_file(a[3], &tbz);
            m->steps = (int)(sb / (6 * 8));
            m->qx = qnamed(m, 0, 0, "x");
            m->qt = qnamed(m, 0, 0, "temb");
            m->qc = qnamed(m, 0, 0, "cond");
            m->qeps = xk_qnn_buf(m->qg[0], 1, 0);
            m->n = xk_qnn_io_bytes(m->qg[0], 0, xk_qnn_io_index(m->qg[0], 0, "x")) / 4;
            m->ne = xk_qnn_io_bytes(m->qg[0], 0, xk_qnn_io_index(m->qg[0], 0, "temb")) / 4;
            m->nc = xk_qnn_io_bytes(m->qg[0], 0, xk_qnn_io_index(m->qg[0], 0, "cond")) / 4;
            m->x = malloc(m->n * 4);
            add_unit(m, U_GLUE, 0, 0, GL_DD_INIT);
            for (int st = 0; st < m->steps; st++) {
                add_unit(m, U_GLUE, 0, st, GL_DD_PRE);
                add_unit(m, U_QNN, 0, 0, 0);
                add_unit(m, U_GLUE, 0, st, GL_DD_POST);
            }
        } else if (!strcmp(ty, "qseq")) {
            m->type = MT_QSEQ;
            qload(m, be, prio, a[0], 0);
            char ob[1024];
            snprintf(ob, sizeof ob, "%s", a[1]);
            for (char *sv, *c = strtok_r(ob, ",", &sv); c; c = strtok_r(NULL, ",", &sv)) add_unit(m, U_QNN, atoi(c), 0, 0);
        } else {
            fprintf(stderr, "k3mm: model type %s\n", ty);
            exit(2);
        }
#else
        fprintf(stderr, "k3mm: QNN model %s needs a build with -DXK_QNN\n", m->name);
        exit(2);
#endif
    } else if (!strcmp(ty, "hrun") || !strcmp(ty, "grun")) {
        char pp[3][560];
        snprintf(pp[0], sizeof pp[0], "%s.plan", a[0]); snprintf(pp[1], sizeof pp[1], "%s.wblob", a[0]);
        snprintf(pp[2], sizeof pp[2], "%s.cblob", a[0]);
        /* field layout: model NAME hrun PLAN_PREFIX INPUT.bin (no ATTN / ROWQ): re-scan */
        memset(a, 0, sizeof a);
        if (sscanf(line, "model %31s %15s %511s %511s", m->name, ty, a[0], a[1]) != 4) { fprintf(stderr, "k3mm: bad line: %s\n", line); exit(2); }
        snprintf(pp[0], sizeof pp[0], "%s.plan", a[0]); snprintf(pp[1], sizeof pp[1], "%s.wblob", a[0]);
        snprintf(pp[2], sizeof pp[2], "%s.cblob", a[0]);
        m->ng = 0;
        m->in = mbpi_read_file(a[1], &sz);
        int nops = 0;
        if (ty[0] == 'h') {
#ifdef XK_HTP
            static int hinit;
            /* lane sharing with QNN contexts (REPORT 14.1 / 16: --share = init bit 8, VTCM + HMX acquired per range) when the
             * models file also loads a QNN HTP context (g_htp_share) */
            if (!hinit) { htp_init(atoi(getenv("XK_HTP_POWER") ? getenv("XK_HTP_POWER") : "1") | (g_htp_share ? 0x100 : 0)); hinit = 1; }
            htp_graph *G = htp_load(pp[0], pp[1], pp[2], m->name);
            htp_prepare(G);
            m->xg = G; m->type = MT_HRUN; m->qkind = KIND_HTP; nops = G->g.n_ops;
            m->xn_in = G->g.n_in; m->xn_out = G->g.n_out;
            for (int i = 0; i < m->xn_in; i++) m->xin_b[i] = htp_tbytes(G, G->g.inputs[i]);
            for (int i = 0; i < m->xn_out; i++) m->xout_b[i] = htp_tbytes(G, G->g.outputs[i]);
            printf("HTPMODEL %s ops=%d cpu_fallback_ops=%d\n", m->name, nops, G->nfallback);
#else
            fprintf(stderr, "k3mm: hrun model %s needs -DXK_HTP\n", m->name); exit(2);
#endif
        } else {
#ifdef XK_AOCL
            static int ginit;
            if (!ginit) { if (xk_aocl_open()) { fprintf(stderr, "k3mm: aocl unavailable\n"); exit(2); } ginit = 1; }
            xk_aocl_graph *G = xk_aocl_load(pp[0], pp[1], pp[2], m->name);
            m->xg = G; m->type = MT_GRUN; m->qkind = KIND_GPU; nops = xk_aocl_n_ops(G);
            m->xn_in = xk_aocl_nio(G, 0); m->xn_out = xk_aocl_nio(G, 1);
            for (int i = 0; i < m->xn_in; i++) m->xin_b[i] = xk_aocl_io_bytes(G, 0, i);
            for (int i = 0; i < m->xn_out; i++) m->xout_b[i] = xk_aocl_io_bytes(G, 1, i);
            printf("AOCLMODEL %s ops=%d cpu_fallback_ops=%d\n", m->name, nops, xk_aocl_cpu_ops(G));
#else
            fprintf(stderr, "k3mm: grun model %s needs -DXK_AOCL\n", m->name); exit(2);
#endif
        }
        add_unit(m, U_GLUE, 0, 0, GL_X_IN);
        for (int i = 0; i < nops; i++) add_unit(m, U_XOP, 0, i, 0);
    } else if (!strcmp(ty, "ort")) {
#ifdef XK_ORT
        /* model NAME ort ONNX INPUT.raw : one ONNX Runtime CPU inference per job (one unit) */
        memset(a, 0, sizeof a);
        if (sscanf(line, "model %31s %15s %511s %511s", m->name, ty, a[0], a[1]) != 4) { fprintf(stderr, "k3mm: bad ort line: %s\n", line); exit(2); }
        m->type = MT_ORT;
        m->ng = 0;
        m->ort = xk_ort_load(a[0], a[1]);
        if (!m->ort) exit(2);
        add_unit(m, U_ORT, 0, 0, 0);
        printf("ORTMODEL %s %s\n", m->name, a[0]);
#else
        fprintf(stderr, "k3mm: ORT model %s needs a build with -DXK_ORT\n", m->name);
        exit(2);
#endif
    } else if (!strcmp(ty, "synth")) {
        m->type = MT_SYNTH;
        m->ng = 0;
        const int nunits = atoi(a[0]);
        m->synth_work = atoi(a[1]);
        m->synth_out = aligned_alloc(64, 64 * 8);
        for (int u = 0; u < nunits; u++) add_unit(m, U_SYNTH, 0, 0, 0);
    } else {
        fprintf(stderr, "k3mm: model type %s\n", ty);
        exit(2);
    }
    for (int i = 0; i < m->ng; i++) {
        mbpi_graph *g = &m->g[i][0];
        m->ops0[i] = malloc(sizeof(mbpi_op) * (size_t)g->n_ops);
        memcpy(m->ops0[i], g->ops, sizeof(mbpi_op) * (size_t)g->n_ops);
        m->g[i][1] = *g;
        m->g[i][1].ops = malloc(sizeof(mbpi_op) * (size_t)g->n_ops);
        memcpy(m->g[i][1].ops, m->ops0[i], sizeof(mbpi_op) * (size_t)g->n_ops);
    }
    if (m->type < MT_SYNTH) build_program(m);
    m->unsafe = calloc((size_t)m->nu + 1, 1);
    for (int k = 0; k < 3; k++) {
        m->optime[k] = calloc((size_t)m->nu, 8);
        m->opcount[k] = calloc((size_t)m->nu, 4);
    }
    g_nmodels++;
}

/* prepare model m for the calling thread's kind; serialised (the fusion switches are process globals) */
static pthread_mutex_t g_prep_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_ddpm_hoist = 1;        /* --ddpm-hoist (default 1, as the ddpm driver) */
static void walker_flags(int argc, char **argv);
static void prepare_model(mm_model *m, int kind)   /* kind = the copy: 0 X100, 1 A100, 2 A100 dc (--dc-mix) */
{
    pthread_mutex_lock(&g_prep_mu);
    const char cc = kind == 2 ? 'D' : kind ? 'A' : 'X';
    const int xa = m->xargc && (strchr(m->xcopies, cc) || strchr(m->xcopies, '*'));
    if (xa) {                                       /* A43d: this model's flags first, then the command line */
        char *mv[64 + 256];
        int n = 0;
        mv[n++] = g_cli_argv[0];
        for (int i = 0; i < m->xargc; i++) mv[n++] = m->xargv[i];
        for (int i = 1; i < g_cli_argc && n < 64 + 256; i++) mv[n++] = g_cli_argv[i];
        walker_flags(n, mv);
    }
    extern int k3_attn_mode, k3_rowq_mode;
    k3_attn_mode = m->attn;
    k3_rowq_mode = m->rowq;
    const int dc_cli = have_dc() ? k3_dc : 0;
    const char *dc_ops_cli = have_dc() ? k3_dc_ops : NULL;  /* --dc / --dc-ops on the command line */
    /* (k3_m5) producer-side plane writes live in one copy's op descriptors: a model whose jobs run on both kinds
     * hands its activations over in the NHWC tensors only */
    const int s8pw_cli = &k3_s8_pw ? k3_s8_pw : 0, dcpw_cli = &k3_dc_pw ? k3_dc_pw : 0;
    if (m->kinds_used == 3 || g_dc_mix) {
        if (&k3_s8_pw) k3_s8_pw = 0;
        if (&k3_dc_pw) k3_dc_pw = 0;
    }
    if (m->dc) {                                    /* A43a dc line: only this model's A100 copy, its own op list */
        const int dcopy = g_dc_mix ? kind == 2 : kind != 0;   /* --dc-mix: copy 2 is the dc copy, copy 1 stays int8 */
        k3_dc = dcopy ? m->dc : 0;
        k3_dc_ops = dcopy && m->dc_ops[0] ? m->dc_ops : NULL;
    }
#if defined(__riscv) && !defined(K3_NO_IME)
    mbpi_backend = kind ? BK_A100 : BK_X100;
#endif
    for (int i = 0; i < m->ng; i++) {
        char tag[96];
        snprintf(tag, sizeof tag, "%s_%s_g%d", m->name, kind == 2 ? "Adc" : kind ? "A" : "X", i);
        mbpi_prepare(&m->g[i][kind], tag);
    }
    if (m->type == MT_DDPM && m->steps > 1 && g_ddpm_hoist) {
        mbpi_graph *G = &m->g[0][kind];
        const int var[2] = {G->inputs[0], G->inputs[1]};
        m->ri[kind] = mbpi_rowinv_plan(G, var, 2);
        int ns, nsh;
        mbpi_rowinv_counts(m->ri[kind], &ns, &nsh);
        printf("ROWINV %s kind=%s skipped_ops=%d shortened_ops=%d\n", m->name, kind == 2 ? "Adc" : kind ? "A" : "X", ns, nsh);
    }
    m->prepared[kind] = 1;
    if (have_dc()) { k3_dc = dc_cli; k3_dc_ops = dc_ops_cli; }
    if (&k3_s8_pw) k3_s8_pw = s8pw_cli;
    if (&k3_dc_pw) k3_dc_pw = dcpw_cli;
    if (xa) {   /* restore the command-line flags; keep the walker-set state as it is after a plain prepare */
        const int be = mbpi_backend, am = k3_attn_mode, rm = k3_rowq_mode;
        walker_flags(g_cli_argc, g_cli_argv);
        mbpi_backend = be; k3_attn_mode = am; k3_rowq_mode = rm;
        if (have_dc()) { k3_dc = dc_cli; k3_dc_ops = dc_ops_cli; }
    }
    pthread_mutex_unlock(&g_prep_mu);
}

/* cut safety: a cut before unit u is unsafe if it falls inside a fused chain of a prepared copy:
 * row op + quantize (impl 4 at i, impl 2 at prep.npad) and fused attention (impl-2 ops closed by an impl-3 head) */
static void mark_unsafe(mm_model *m)
{
    if (g_dc_mix && m->prepared[2] && have_dc())   /* A43c: direct-conv chains of the dc copy */
        for (int u = 0; u < m->nu; u++) {
            if (m->u[u].type != U_OP || m->u[u].op != 0) continue;
            const mbpi_graph *g = &m->g[m->u[u].graph][2];
            for (int i = 0; i < g->n_ops; i++) {
                int lo, hi;
                if (k3_dc_span(g, i, &lo, &hi))
                    for (int j = lo + 1; j <= hi && j < g->n_ops; j++) m->unsafe[u + j] = 1;
            }
        }
    for (int k = 0; k < 3; k++) {
        if (!m->prepared[k]) continue;
        for (int u = 0; u < m->nu; u++) {
            if (m->u[u].type != U_OP || m->u[u].op != 0) continue;
            const int gi = m->u[u].graph;
            mbpi_graph *g = &m->g[gi][k];
            int open = -1;
            for (int i = 0; i < g->n_ops; i++) {
                const int im = g->ops[i].impl;
                if (im == 4) {
                    const int q = g->ops[i].prep.npad;
                    for (int j = i + 1; j <= q && j < g->n_ops; j++) m->unsafe[u + j] = 1;
#ifdef XW_INTERP_DCSKIP
                } else if (im == 2 && g->ops[i].dcskip) {
                    /* (k3_m5) skipped by the direct-conv plan: the work is in the direct conv (or its producer's plane
                     * writes); within one copy no hand-off crosses the cut, so it opens no chain (--dc-mix hand-offs
                     * between copies are covered by k3_dc_span above) */
#endif
                } else if (im == 2) {
                    int rowq_owned = i > 0 && g->ops[i - 1].impl == 4 && g->ops[i - 1].prep.npad == i;
                    if (!rowq_owned && open < 0) open = i;
                } else if (im == 3) {
                    if (open >= 0)
                        for (int j = open + 1; j <= i; j++) m->unsafe[u + j] = 1;
                    open = -1;
                }
            }
            if (open >= 0)
                for (int j = open + 1; j < g->n_ops; j++) m->unsafe[u + j] = 1;
        }
    }
}

/* ---- the executor (xw_exec) ------------------------------------------------------------------------------------- */
static void die(const char *what, const char *path) { fprintf(stderr, "k3mm: %s in %s\n", what, path); exit(2); }

static int ex_model_index(void *c, const char *name)
{   /* a node's model: NAME, or the first NAME@K */
    (void)c;
    for (int i = 0; i < g_nmodels; i++)
        if (!strcmp(g_models[i].name, name)) return i;
    const size_t n = strlen(name);
    for (int i = 0; i < g_nmodels; i++)
        if (!strncmp(g_models[i].name, name, n) && g_models[i].name[n] == '@') return i;
    return -1;
}
static int ex_model_for_kind(void *c, int model, char letter)
{   /* MODEL@K for this kind if loaded, else MODEL */
    (void)c;
    char nm[48];
    snprintf(nm, sizeof nm, "%s", g_models[model].name);
    if (strchr(nm, '@')) *strchr(nm, '@') = 0;
    snprintf(nm + strlen(nm), sizeof nm - strlen(nm), "@%c", letter);
    for (int q = 0; q < g_nmodels; q++)
        if (!strcmp(g_models[q].name, nm)) return q;
    return model;
}
static const char *ex_check_entry(void *c, int model, int kind, int accel, int impl, int u0, int u1)
{
    (void)c;
    const mm_model *m = &g_models[model];
    if (impl < 0 || impl > 1) return "entry impl";
    /* A43a: a dc model runs only its A100 dc copy (impl 1); impl 1 only for dc models on the A100 */
    if (impl && !kind) return "impl 1 entry on the X100";
    if (impl && !m->dc) return "impl 1 entry of a model without a dc line";
    if (m->dc && !impl && !g_dc_mix) return "dc model entry without impl 1 (one implementation per job)";
    if (m->qkind ? m->qkind != kind : accel) return "entry kind has no implementation of its model";
    if (u0 < 0 || u1 > m->nu || u0 >= u1) return "entry unit range";
    if (!accel) g_models[model].kinds_used |= 1 << kind;
    return NULL;
}
static __thread void *t_solo;
static void ex_thread_init(void *c, xw_team *solo)
{
    (void)c;
    t_solo = solo;
    mbpi_cur_team = solo;             /* never the classic pools (not started in mm mode) */
}
static void ex_prepare(void *c, int kind)
{
    (void)c;
    for (int i = 0; i < g_nmodels; i++)
        if (g_models[i].ng) {
            prepare_model(&g_models[i], kind);
            if (kind && g_dc_mix && g_models[i].dc) prepare_model(&g_models[i], 2);   /* A43c dc copy */
        }
}
static int g_units;
static int ex_after_prepare(void *c)
{
    (void)c;
    for (int i = 0; i < g_nmodels; i++) mark_unsafe(&g_models[i]);
    for (int i = 0; i < g_nmodels; i++) {
        mm_model *m = &g_models[i];
        int diff = 0, nops = 0;
        if (m->prepared[0] && m->prepared[1])
            for (int gi = 0; gi < m->ng; gi++)
                for (int o = 0; o < m->g[gi][0].n_ops; o++, nops++) diff += m->g[gi][0].ops[o].impl != m->g[gi][1].ops[o].impl;
        int nsafe = 0;
        for (int u = 1; u < m->nu; u++) nsafe += !m->unsafe[u];
        printf("MMMODEL %s units=%d safe_cuts=%d prepared_X=%d prepared_A=%d impl_diff=%d/%d\n", m->name, m->nu, nsafe,
               m->prepared[0], m->prepared[1], diff, nops);
        if (m->kinds_used == 3) printf("MMPW %s both kinds: prepared without producer-side plane writes\n", m->name);
        if (g_dc_mix && m->dc && have_dc()) {       /* A43c: the dc copy and its chains */
            int nch = 0, ddiff = 0;
            for (int gi = 0; gi < m->ng && m->prepared[2]; gi++)
                for (int o = 0; o < m->g[gi][2].n_ops; o++) {
                    int lo, hi;
                    if (k3_dc_span(&m->g[gi][2], o, &lo, &hi)) {
                        nch++;
                        if (g_units) printf("DCSPAN %s g%d op=%d lo=%d hi=%d\n", m->name, gi, o, lo, hi);
                    }
                    if (m->prepared[1]) ddiff += m->g[gi][1].ops[o].impl != m->g[gi][2].ops[o].impl;
                }
            printf("MMDCMIX %s prepared_Adc=%d dc_chains=%d impl_diff_A_Adc=%d safe_cuts=%d\n", m->name, m->prepared[2],
                   nch, ddiff, nsafe);
        }
        if (g_units)
            for (int u = 0; u < m->nu; u++) {
                const mm_unit *x = &m->u[u];
                const int iX = x->type == U_OP && m->prepared[0] ? m->g[x->graph][0].ops[x->op].impl : -1;
                const int iA = x->type == U_OP && m->prepared[1] ? m->g[x->graph][1].ops[x->op].impl : -1;
                printf("UNIT %s %d %s %d %d %s %d %d %d\n", m->name, u, x->type == U_OP ? "op" : x->type == U_XOP ? "xop" : x->type == U_ORT ? "ort" : "glue", x->graph,
                       x->op, x->type == U_OP ? mbpi_kind_names[m->g[x->graph][0].ops[x->op].kind] : "-", iX, iA,
                       !m->unsafe[u]);
            }
    }
    return 0;
}
static int ex_cut_unsafe(void *c, int model, int u) { (void)c; return g_models[model].unsafe[u]; }
static void ex_run(void *ctx, const xw_call *c)
{
    (void)ctx;
    const int model = c->model, kind = c->kind, impl = c->impl, u0 = c->u0, u1 = c->u1;
    xw_team *team = c->team;
    /* the prepared copy: kind 0 -> 0; kind 1 -> 1 (without --dc-mix a dc model's copy 1 is its dc copy), --dc-mix
     * impl 1 -> the dc copy 2; accelerator kinds keep their kind (unit types decide) */
    const int copy = kind >= KIND_HTP ? kind : !kind ? 0 : (g_dc_mix && impl ? 2 : 1);
    if (team != t_solo) {
        mbpi_cur_team = team;
        run_units(&g_models[model], copy, u0, u1);
        mbpi_cur_team = t_solo;
    } else run_units(&g_models[model], copy, u0, u1);
}
static void ex_table_report(void *c)
{
    (void)c;
    for (int i = 0; i < g_nmodels; i++)
        if (g_models[i].type == MT_SYNTH)
            printf("SYNTH %s bad_items=%ld\n", g_models[i].name, (long)atomic_exchange(&g_models[i].synth_bad, 0));
}

/* the interpreter's team hooks (mbpi_parallel / mbpi_pool_size / mbpi_pool_is_static inside a walker) */
int mbpi_team_size(void *t) { return xw_team_size((xw_team *)t); }
void mbpi_team_parallel(void *t, int64_t n, int64_t grain, mbpi_range_fn fn, void *ctx)
{
    xw_team_parallel((xw_team *)t, n, grain, (xw_range_fn)fn, ctx);
}
int mbpi_team_static(void) { return xw_team_static(); }

/* ---- hooks: --kinds, /proc/stat snapshots, traces ----------------------------------------------------------------- */
static const char *g_kinds = "", *g_out = "mm";
static void hk_adjust_used(void *c, uint8_t *used)
{
    (void)c;
    if (strchr(g_kinds, 'X')) { int any = 0; for (int h = 0; h < 8; h++) any |= used[h]; if (!any) used[0] = 1; }
    if (strchr(g_kinds, 'A')) { int any = 0; for (int h = 8; h < 16; h++) any |= used[h]; if (!any) used[8] = 1; }
    if (strchr(g_kinds, 'H') && !used[17]) used[16] = 1;
}
static void snap_stat(const char *path)
{
    FILE *i = fopen("/proc/stat", "r"), *o = fopen(path, "w");
    char line[512];
    if (i && o)
        while (fgets(line, sizeof line, i))
            if (!strncmp(line, "cpu", 3) && line[3] >= '0' && line[3] <= '9') fputs(line, o);
    if (i) fclose(i);
    if (o) fclose(o);
}
static void hk_window(void *c, int t, int which)
{
    (void)c;
    char p[600];
    snprintf(p, sizeof p, "%s.%d.stat%d", g_out, t, which);
    snap_stat(p);
}
static void hk_table_done(void *c, int t, const xw_table *T)
{
    (void)c;
    char p[600];
    snprintf(p, sizeof p, "%s.%d.csv", g_out, t);
    xw_trace_write_csv(T, p, "k3mm");
}

static int place_hart(int hart) { return mb_place_current_thread(hart); }

static void walker_flags(int argc, char **argv)
{
    mbpi_setup_flags(argc, argv);
    /* activation layouts: off in the walker by default (a graph is prepared per kind and shares its tensors, so a
     * packed tensor's producer and readers can land on different kinds; hand-offs stay row-major) */
    k3_layout_mode = atoi(mbpi_argval(argc, argv, "--layout", "0"));
    { extern int mbpi_pool_mode; mbpi_pool_mode = 1; }
}

/* ---- mm --serve SPEC: request-driven epochs for the forest_dog loop (XPU-RT sims/forest_dog, vipcl.py --board) ------
 * Every request group of the board protocol (xw_serve_proto.h) is one epoch of the table (hyper_ms 0: no gates); the
 * nodes the group does not ask for are dropped for that epoch, so the walker runs the asked-for nodes exactly as the
 * XPU-RT schedule places them. SPEC lines:
 *   serve WIRE in N T:DIMS[*SCALE].. out M T:DIMS.. models M1[,M2..]
 * The wire inputs (scaled) are the first elements of each listed model's input record (the rest of the record, e.g. a
 * CLIPSeg prompt embedding, stays as loaded); the reply is the listed models' graph outputs concatenated. A request
 * group asking for a wire model twice is split into consecutive epochs. Per entry a K3MMTRACE line (stderr), per
 * request a K3MMREQ line. */
typedef struct {
    char name[32];
    int nin, nout, nm, mi[8];
    xws_tensor in[XWS_MAXT], out[XWS_MAXT];
    int64_t win_n, wout_n;
    float *buf;
    uint16_t *wout;
} sv_wire;
static sv_wire g_sv[16];
static int g_nsv;
static int g_serve;                         /* --serve given */
static _Atomic uint32_t g_sv_rel;           /* epochs released */
static _Atomic uint32_t g_sv_end;           /* input closed */
static int64_t *g_sv_st, *g_sv_en;          /* per entry: start / end ns of its last epoch, set before its publish */
static int16_t *g_sv_stat;

static void serve_load(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) die("cannot open", path);
    char line[4096];
    while (fgets(line, sizeof line, f)) {
        char *tok[64];
        int nt = 0;
        for (char *sv, *c = strtok_r(line, " \t\r\n", &sv); c && nt < 64; c = strtok_r(NULL, " \t\r\n", &sv)) tok[nt++] = c;
        if (!nt || tok[0][0] == '#' || strcmp(tok[0], "serve")) continue;
        if (g_nsv == 16) die("too many serve lines", path);
        sv_wire *v = &g_sv[g_nsv++];
        snprintf(v->name, sizeof v->name, "%s", tok[1]);
        int i = 2;
        if (i >= nt || strcmp(tok[i++], "in")) die("serve: expected in", path);
        v->nin = atoi(tok[i++]);
        for (int j = 0; j < v->nin; j++) { xws_parse_tensor(&v->in[j], tok[i++]); v->win_n += v->in[j].n; }
        if (i >= nt || strcmp(tok[i++], "out")) die("serve: expected out", path);
        v->nout = atoi(tok[i++]);
        for (int j = 0; j < v->nout; j++) { xws_parse_tensor(&v->out[j], tok[i++]); v->wout_n += v->out[j].n; }
        if (i + 1 >= nt || strcmp(tok[i++], "models")) die("serve: expected models", path);
        for (char *sv, *c = strtok_r(tok[i], ",", &sv); c; c = strtok_r(NULL, ",", &sv)) {
            const int mi = ex_model_index(NULL, c);
            if (mi < 0 || strcmp(g_models[mi].name, c)) xws_die("serve: no model", c);
            v->mi[v->nm++] = mi;
        }
        int64_t gout = 0;
        for (int k = 0; k < v->nm; k++) {
            mm_model *m = &g_models[v->mi[k]];
            mbpi_graph *G = &m->g[0][0];
            int64_t gin = 0;
            if (m->type == MT_DDPM) {                /* one record: cond nc + x_init n + noise steps x n; out x (n) */
                if ((int64_t)(m->nc + m->n + (size_t)m->steps * m->n) != v->win_n)
                    xws_die("serve: a ddpm wire input must be cond + x_init + steps x noise elements:", m->name);
                gout += (int64_t)m->n;
                continue;
            }
            if (m->type != MT_RUN) xws_die("serve: only run and ddpm models:", m->name);
            for (int t = 0; t < G->n_in; t++) {
                if (G->t[G->inputs[t]].dtype != DT_F32) xws_die("serve: input not fp32:", m->name);
                gin += G->t[G->inputs[t]].nelem;
            }
            for (int t = 0; t < G->n_out; t++) {
                if (G->t[G->outputs[t]].dtype != DT_F32) xws_die("serve: output not fp32:", m->name);
                gout += G->t[G->outputs[t]].nelem;
            }
            if (gin < v->win_n) xws_die("serve: graph has fewer input elements than the wire inputs:", m->name);
        }
        if (gout != v->wout_n) xws_die("serve: the listed models' outputs differ from the wire outputs of", v->name);
        v->buf = malloc((size_t)(v->win_n > v->wout_n ? v->win_n : v->wout_n) * 4);
        v->wout = malloc((size_t)v->wout_n * 2);
    }
    fclose(f);
    if (!g_nsv) die("no serve lines", path);
}

static int hk_epoch_gate(void *c, int t, int ep)
{
    (void)c; (void)t;
    const uint32_t need = (uint32_t)ep + 1;
    for (;;) {
        const uint32_t r = atomic_load_explicit(&g_sv_rel, memory_order_seq_cst);
        if (r >= need) return 1;
        if (atomic_load_explicit(&g_sv_end, memory_order_seq_cst)) return 0;
        fx_wait(&g_sv_rel, r, 2000000);
    }
}

static void hk_entry_done(void *c, const xw_table *T, int e, int ep, int64_t st, int64_t en, int status)
{
    (void)c; (void)T; (void)ep;
    g_sv_st[e] = st;
    g_sv_en[e] = en;
    g_sv_stat[e] = (int16_t)status;
}

/* stage a wire input (fp32, scaled) into model mi; append model mi's outputs to dst; returns the elements written */
static void sv_stage(int mi, const float *src, int64_t n)
{
    mm_model *m = &g_models[mi];
    memcpy(m->type == MT_DDPM ? (void *)m->win : (void *)m->in, src, (size_t)n * 4);
}
static int64_t sv_out(int mi, float *dst)
{
    mm_model *m = &g_models[mi];
    if (m->type == MT_DDPM) { memcpy(dst, m->x, m->n * 4); return (int64_t)m->n; }
    mbpi_graph *G = &m->g[0][0];
    int64_t o = 0;
    for (int t = 0; t < G->n_out; t++) {
        memcpy(dst + o, G->t[G->outputs[t]].data, tb(G, G->outputs[t]));
        o += G->t[G->outputs[t]].nelem;
    }
    return o;
}
static void sv_wire_in(sv_wire *s, const uint16_t *in)     /* fp16 wire input -> s->buf (fp32, scaled) */
{
    xws_h2f(in, s->buf, s->win_n);
    int64_t o = 0;
    for (int t = 0; t < s->nin; t++) {
        if (s->in[t].scale != 1.0f)
            for (int64_t i = 0; i < s->in[t].n; i++) s->buf[o + i] *= s->in[t].scale;
        o += s->in[t].n;
    }
}

typedef struct { uint32_t id; int w; uint16_t *in; } sv_req;

static void serve_epoch(xw_table *T, const int *jm, uint32_t v, sv_req *r, int nr)
{
    const xw_table_desc *D = T->d;
    uint8_t present[MM_MAXM] = {0};
    for (int q = 0; q < nr; q++)
        for (int k = 0; k < g_sv[r[q].w].nm; k++) present[g_sv[r[q].w].mi[k]] = 1;
    for (int j = 0; j < D->njobs; j++) atomic_store_explicit(&T->drop[j], present[jm[j]] ? 0 : v, memory_order_release);
    for (int q = 0; q < nr; q++) {               /* stage the inputs into each listed model's input record */
        sv_wire *s = &g_sv[r[q].w];
        sv_wire_in(s, r[q].in);
        for (int k = 0; k < s->nm; k++) sv_stage(s->mi[k], s->buf, s->win_n);
    }
    atomic_store_explicit(&g_sv_rel, v, memory_order_seq_cst);
    fx_wake(&g_sv_rel);
    for (int e = 0; e < D->nent; e++)
        while (atomic_load_explicit(&T->done[e], memory_order_acquire) < v) {
            struct timespec ts = {0, 20000};
            nanosleep(&ts, NULL);
        }
    for (int e = 0; e < D->nent; e++) {          /* per-entry trace: the per-core timeline of this epoch */
        const xw_entry_desc *x = &D->ent[e];
        if (g_sv_stat[e]) continue;
        char cl[256];
        int n = 0;
        for (int c = 0; c < x->ncpu; c++) n += snprintf(cl + n, sizeof cl - n, "%s%d", c ? "," : "", x->cpus[c]);
        fprintf(stderr, "K3MMTRACE ep=%u node=%s group=%d st_ms=%.3f en_ms=%.3f cpus=%s\n", v, D->nodes[x->node].name,
                x->group, g_sv_st[e] / 1e6, g_sv_en[e] / 1e6, cl);
    }
    for (int q = 0; q < nr; q++) {
        sv_wire *s = &g_sv[r[q].w];
        int64_t t1 = INT64_MAX, t2 = 0, o = 0;
        for (int e = 0; e < D->nent; e++) {
            int mine = 0;
            for (int k = 0; k < s->nm; k++) mine |= T->e[e].model == s->mi[k];
            if (!mine || g_sv_stat[e]) continue;
            if (g_sv_st[e] < t1) t1 = g_sv_st[e];
            if (g_sv_en[e] > t2) t2 = g_sv_en[e];
        }
        for (int k = 0; k < s->nm; k++) o += sv_out(s->mi[k], s->buf + o);
        xws_f2h(s->buf, s->wout, s->wout_n);
        if (t1 == INT64_MAX) t1 = t2 = mm_now();
        xws_reply(r[q].id, 0, t1 / 1e6, t2 / 1e6, s->wout, s->wout_n);
        fprintf(stderr, "K3MMREQ ep=%u model=%s id=%u t_start_ms=%.3f t_end_ms=%.3f\n", v, s->name, r[q].id, t1 / 1e6, t2 / 1e6);
    }
}

/* main thread of the served table: the request loop */
static void hk_drive(void *c, int t, xw_table *T)
{
    (void)c; (void)t;
    const xw_table_desc *D = T->d;
    for (int k = 0; k < g_nsv; k++) xws_model_line(k, g_sv[k].name, g_sv[k].nin, g_sv[k].in, g_sv[k].nout, g_sv[k].out);
    xws_wr("READY\n", 6);
    int *jm = calloc((size_t)D->njobs + 1, sizeof(int));
    for (int e = 0; e < D->nent; e++) jm[D->ent[e].job] = T->e[e].model;
    for (int k = 0; k < g_nsv; k++)
        for (int i = 0; i < g_sv[k].nm; i++) {
            int any = 0;
            for (int e = 0; e < D->nent; e++) any |= T->e[e].model == g_sv[k].mi[i];
            if (!any) xws_die("serve: a model of the spec has no table entries:", g_models[g_sv[k].mi[i]].name);
        }
    uint32_t v = 0;
    sv_req held[64];
    int nh = 0;
    for (;;) {
        uint32_t h[4];
        if (!xws_rd(h, 16)) break;
        if (h[0] != XWS_MAGIC) { fprintf(stderr, "k3mm serve: bad magic\n"); break; }
        if (h[2] == 0xFFFFFFFFu) {
            const double now = mm_now() / 1e6;
            xws_reply(h[1], 0, now, now, NULL, 0);
            continue;
        }
        if (h[2] >= (uint32_t)g_nsv || nh == 64) { fprintf(stderr, "k3mm serve: bad model %u\n", h[2]); break; }
        uint16_t *in = malloc((size_t)g_sv[h[2]].win_n * 2);
        if (!xws_rd(in, (size_t)g_sv[h[2]].win_n * 2)) { free(in); break; }
        held[nh++] = (sv_req){h[1], (int)h[2], in};
        if (!(h[3] & 1u)) continue;
        for (int a = 0; a < nh;) {
            int b = a + 1;
            while (b < nh) {
                int dup = 0;
                for (int q = a; q < b; q++) dup |= held[q].w == held[b].w;
                if (dup) break;
                b++;
            }
            if ((int)v + 1 > D->epochs) { fprintf(stderr, "k3mm serve: table epochs exhausted\n"); goto end; }
            serve_epoch(T, jm, ++v, held + a, b - a);
            a = b;
        }
        for (int q = 0; q < nh; q++) free(held[q].in);
        nh = 0;
    }
end:
    atomic_store_explicit(&g_sv_end, 1, memory_order_seq_cst);
    fx_wake(&g_sv_rel);
    free(jm);
    fprintf(stderr, "k3mm serve: %u epochs served\n", v);
}

/* ---- mm --serve-periodic SPEC [--window-ms 20]: the periodic XPU-RT table in lockstep with a simulator ------------
 * The table (hyper_ms H > 0) runs on a virtual clock v that advances with the wall clock only inside a granted window
 * [k W, (k+1) W) and is frozen between windows, so board time maps 1:1 onto sim time. Every entry passes the entry
 * gate: it starts only while v < window end (roots also only once v >= their table start); entries that started run
 * to completion (overrun), then v freezes at the last end. Per window the sim sends the inputs of the jobs released in
 * it; the board stages them (only while no entry runs), grants the window, and replies with every wire job completed
 * in it (virtual start / end and outputs). Protocol (xw_serve_proto.h framing, fp16 tensors):
 *   startup: MODEL lines, then `NODE k period_ms instances_per_hyperperiod` per wire model, then READY
 *   window:  <IIII> 0x32525157, k, njobs, 0; per job <II> wire model, instance (global count); its inputs
 *   reply:   <IIII> 0x32525157, k, ncompleted, 0; per job <IIII> wire model, instance, status, 0, <dd> v_start_ms,
 *            v_end_ms, then its outputs. EOF ends the run. */
#define PV_MAGIC 0x32525157u
static int g_pv;
static double g_pv_win_ms = 20.0;
static pthread_mutex_t g_pv_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_pv_cv = PTHREAD_COND_INITIALIZER;
/* Partitions: harts connected through shared entries (union of every entry's CPU set). Partitions share no entries
 * and, in the forest_dog tables, no on-board data (data flows through the sim), so each keeps its own virtual clock:
 * a long op group in one partition does not hold the window of another. An interleaved table is one partition. */
#define PV_MAXP XW_MAXH
static int g_pv_npart, g_pv_hart_part[XW_MAXH];
static int g_pv_on[PV_MAXP], g_pv_running[PV_MAXP], g_pv_blocked[PV_MAXP], g_pv_end;
static int64_t g_pv_vbase[PV_MAXP], g_pv_wbase[PV_MAXP], g_pv_vfrozen[PV_MAXP], g_pv_wend;
static __thread int t_pv_counted, t_pv_part;
typedef struct { int e, ep; int64_t st, en; int16_t status; } pv_rec;
static pv_rec *g_pv_rec;
static int g_pv_nrec, g_pv_caprec;

static void pv_partitions(const xw_table_desc *D)
{
    int par[XW_MAXH];
    for (int h = 0; h < XW_MAXH; h++) par[h] = h;
    #define PV_FIND(x) ({ int _r = (x); while (par[_r] != _r) _r = par[_r]; _r; })
    for (int e = 0; e < D->nent; e++)
        for (int c = 1; c < D->ent[e].ncpu; c++) {
            const int a = PV_FIND(D->ent[e].cpus[0]), b = PV_FIND(D->ent[e].cpus[c]);
            if (a != b) par[b] = a;
        }
    int id[XW_MAXH];
    for (int h = 0; h < XW_MAXH; h++) id[h] = -1;
    g_pv_npart = 0;
    for (int h = 0; h < XW_MAXH; h++) {
        const int r = PV_FIND(h);
        if (id[r] < 0) id[r] = g_pv_npart++;
        g_pv_hart_part[h] = id[r];
    }
    #undef PV_FIND
    int used[PV_MAXP] = {0};
    for (int e = 0; e < D->nent; e++) used[g_pv_hart_part[D->ent[e].cpus[0]]] = 1;
    int n = 0;
    for (int q = 0; q < g_pv_npart; q++) n += used[q];
    fprintf(stderr, "k3mm serve: %d clock partition(s) in use\n", n);
}
static inline int pv_part_of(const xw_table *T, int e) { return g_pv_hart_part[T->d->ent[e].cpus[0]]; }
static int64_t pv_now_locked(int q) { return g_pv_on[q] ? g_pv_vbase[q] + (xw_os_now_ns() - g_pv_wbase[q]) : g_pv_vfrozen[q]; }
static int64_t hk_pv_now(void *c)
{
    (void)c;
    pthread_mutex_lock(&g_pv_mu);
    const int64_t v = pv_now_locked(t_pv_part);
    pthread_mutex_unlock(&g_pv_mu);
    return v;
}
static void pv_timedwait(int64_t ns)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_nsec += ns;
    ts.tv_sec += ts.tv_nsec / 1000000000L;
    ts.tv_nsec %= 1000000000L;
    pthread_cond_timedwait(&g_pv_cv, &g_pv_mu, &ts);
}
static int hk_pv_gate(void *c, const xw_table *T, int e, int ep, int64_t at_v)
{
    (void)c; (void)ep;
    const int q = pv_part_of(T, e);
    t_pv_part = q;
    pthread_mutex_lock(&g_pv_mu);
    for (;;) {
        if (g_pv_end || xw_stopping()) { pthread_mutex_unlock(&g_pv_mu); return 0; }
        const int64_t v = pv_now_locked(q);
        if (g_pv_on[q] && v < g_pv_wend && (at_v < 0 || v >= at_v)) {
            g_pv_running[q]++;
            t_pv_counted = 1;
            pthread_mutex_unlock(&g_pv_mu);
            return 1;
        }
        if (g_pv_on[q] && at_v >= 0 && v < at_v && at_v < g_pv_wend) {     /* the gate lies in this window: wait for it */
            const int64_t d = at_v - v;
            pthread_mutex_unlock(&g_pv_mu);
            if (d > 300000) {
                struct timespec ts = {0, (long)(d - 200000)};
                nanosleep(&ts, NULL);
            } else cpu_relax();
            pthread_mutex_lock(&g_pv_mu);
            continue;
        }
        pv_timedwait(2000000);
    }
}
static void hk_pv_blocked(void *c, int d)      /* a running master sleeps on its helpers */
{
    (void)c;
    pthread_mutex_lock(&g_pv_mu);
    g_pv_blocked[t_pv_part] += d;
    if (g_pv_running[t_pv_part] == g_pv_blocked[t_pv_part]) pthread_cond_broadcast(&g_pv_cv);
    pthread_mutex_unlock(&g_pv_mu);
}
static void hk_pv_done(void *c, const xw_table *T, int e, int ep, int64_t st, int64_t en, int status)
{
    (void)c;
    const int q = pv_part_of(T, e);
    pthread_mutex_lock(&g_pv_mu);
    if (t_pv_counted) { g_pv_running[q]--; t_pv_counted = 0; }
    if (g_pv_nrec == g_pv_caprec) {
        g_pv_caprec = g_pv_caprec ? 2 * g_pv_caprec : 1024;
        g_pv_rec = realloc(g_pv_rec, sizeof(pv_rec) * (size_t)g_pv_caprec);
    }
    g_pv_rec[g_pv_nrec++] = (pv_rec){e, ep, st, en, (int16_t)status};
    if (g_pv_running[q] == g_pv_blocked[q]) pthread_cond_broadcast(&g_pv_cv);
    pthread_mutex_unlock(&g_pv_mu);
}

typedef struct { int w, g, cnt, status; int64_t st, en; } pv_job;

static void hk_pv_drive(void *c, int t, xw_table *T)
{
    (void)c; (void)t;
    const xw_table_desc *D = T->d;
    const int64_t W = (int64_t)(g_pv_win_ms * 1e6), H = T->H;
    int *jlast = malloc(sizeof(int) * (size_t)(D->njobs + 1)), *jfirst = malloc(sizeof(int) * (size_t)(D->njobs + 1));
    for (int j = 0; j <= D->njobs; j++) jlast[j] = jfirst[j] = -1;
    for (int e = 0; e < D->nent; e++) {
        const int j = D->ent[e].job;
        if (jlast[j] < 0 || D->ent[e].group > D->ent[jlast[j]].group) jlast[j] = e;
        if (jfirst[j] < 0 || D->ent[e].group < D->ent[jfirst[j]].group) jfirst[j] = e;
    }
    int wire_of[MM_MAXM];
    for (int i = 0; i < MM_MAXM; i++) wire_of[i] = -1;
    for (int k = 0; k < g_nsv; k++)
        for (int i = 0; i < g_sv[k].nm; i++) wire_of[g_sv[k].mi[i]] = k;
    int64_t *jst = calloc((size_t)D->njobs + 1, sizeof(int64_t));
    for (int k = 0; k < g_nsv; k++) xws_model_line(k, g_sv[k].name, g_sv[k].nin, g_sv[k].in, g_sv[k].nout, g_sv[k].out);
    for (int k = 0; k < g_nsv; k++) {                   /* each wire model's period from its first model's node */
        double per = 0;
        for (int nd = 0; nd < D->nnodes; nd++)
            if (T->node_model[nd] == g_sv[k].mi[0]) per = D->nodes[nd].period_ms;
        if (per <= 0) xws_die("serve: a wire model has no node in the table:", g_sv[k].name);
        char l[160];
        const int n = snprintf(l, sizeof l, "NODE %d %.3f %d\n", k, per, (int)(D->hyper_ms / per + 0.5));
        xws_wr(l, (size_t)n);
    }
    xws_wr("READY\n", 6);
    pv_job *pj = NULL;
    int npj = 0, cappj = 0;
    pv_rec *recs = NULL;
    int caprecs = 0;
    for (;;) {
        uint32_t h[4];
        if (!xws_rd(h, 16)) break;
        if (h[0] != PV_MAGIC) { fprintf(stderr, "k3mm serve: bad window magic\n"); break; }
        const uint32_t k = h[1];
        for (uint32_t q = 0; q < h[2]; q++) {           /* stage the released jobs' inputs (no entry runs now) */
            uint32_t jg[2];
            if (!xws_rd(jg, 8) || jg[0] >= (uint32_t)g_nsv) goto end;
            sv_wire *s = &g_sv[jg[0]];
            uint16_t *in = malloc((size_t)s->win_n * 2);
            if (!xws_rd(in, (size_t)s->win_n * 2)) { free(in); goto end; }
            sv_wire_in(s, in);
            for (int i = 0; i < s->nm; i++) sv_stage(s->mi[i], s->buf, s->win_n);
            free(in);
        }
        if ((int64_t)(k + 1) * W > (int64_t)D->epochs * H) { fprintf(stderr, "k3mm serve: table epochs exhausted\n"); break; }
        pthread_mutex_lock(&g_pv_mu);                    /* grant the window to every partition */
        g_pv_wend = (int64_t)(k + 1) * W;
        const int64_t wnow = xw_os_now_ns();
        for (int q = 0; q < g_pv_npart; q++)
            if (!g_pv_on[q]) {
                g_pv_vbase[q] = g_pv_vfrozen[q] > (int64_t)k * W ? g_pv_vfrozen[q] : (int64_t)k * W;
                g_pv_wbase[q] = wnow;
                g_pv_on[q] = 1;
            }
        pthread_cond_broadcast(&g_pv_cv);
        for (;;) {      /* a partition's window ends when its v passed it and each of its running entries is done or
                         * sleeps on helpers parked at their gates; the window ends when every partition froze */
            int open = 0;
            for (int q = 0; q < g_pv_npart; q++) {
                if (!g_pv_on[q]) continue;
                const int64_t v = pv_now_locked(q);
                if (v >= g_pv_wend && g_pv_running[q] == g_pv_blocked[q]) { g_pv_vfrozen[q] = v; g_pv_on[q] = 0; }
                else open = 1;
            }
            if (!open) break;
            pv_timedwait(100000);
        }
        const int nrec = g_pv_nrec;                      /* take this window's records */
        if (nrec > caprecs) { caprecs = nrec; recs = realloc(recs, sizeof(pv_rec) * (size_t)caprecs); }
        memcpy(recs, g_pv_rec, sizeof(pv_rec) * (size_t)nrec);
        g_pv_nrec = 0;
        pthread_mutex_unlock(&g_pv_mu);
        int ndone = 0;
        for (int r = 0; r < nrec; r++) {
            const pv_rec *x = &recs[r];
            const xw_entry_desc *ed = &D->ent[x->e];
            if (x->status == 0) {
                char cl[256];
                int n = 0;
                for (int cc = 0; cc < ed->ncpu; cc++) n += snprintf(cl + n, sizeof cl - n, "%s%d", cc ? "," : "", ed->cpus[cc]);
                fprintf(stderr, "K3MMTRACE win=%u ep=%d node=%s group=%d st_ms=%.3f en_ms=%.3f cpus=%s\n", k, x->ep,
                        D->nodes[ed->node].name, ed->group, x->st / 1e6, x->en / 1e6, cl);
            }
            if (x->e == jfirst[ed->job]) jst[ed->job] = x->st;
            if (x->e != jlast[ed->job]) continue;
            const int mi = T->e[x->e].model, w = wire_of[mi];
            if (w < 0) continue;
            const int ninst = (int)(D->hyper_ms / D->nodes[ed->node].period_ms + 0.5);
            const int g = x->ep * ninst + ed->inst;
            int f = -1;
            for (int i = 0; i < npj; i++)
                if (pj[i].w == w && pj[i].g == g) f = i;
            if (f < 0) {
                if (npj == cappj) { cappj = cappj ? 2 * cappj : 64; pj = realloc(pj, sizeof(pv_job) * (size_t)cappj); }
                pj[npj] = (pv_job){w, g, 0, 0, INT64_MAX, 0};
                f = npj++;
            }
            pv_job *p = &pj[f];
            p->cnt++;
            if (x->status) p->status = x->status;
            if (jst[ed->job] < p->st) p->st = jst[ed->job];
            if (x->en > p->en) p->en = x->en;
            if (p->cnt == g_sv[w].nm) ndone++;
        }
        const uint32_t hr[4] = {PV_MAGIC, k, (uint32_t)ndone, 0};
        xws_wr(hr, 16);
        for (int i = 0; i < npj;) {                      /* reply with every wire job completed in this window */
            pv_job *p = &pj[i];
            if (p->cnt < g_sv[p->w].nm) { i++; continue; }
            sv_wire *s = &g_sv[p->w];
            int64_t o = 0;
            for (int m = 0; m < s->nm; m++) o += sv_out(s->mi[m], s->buf + o);
            xws_f2h(s->buf, s->wout, s->wout_n);
            const uint32_t jh[4] = {(uint32_t)p->w, (uint32_t)p->g, (uint32_t)p->status, 0};
            const double tt[2] = {p->st / 1e6, p->en / 1e6};
            xws_wr(jh, 16);
            xws_wr(tt, 16);
            xws_wr(s->wout, (size_t)s->wout_n * 2);
            fprintf(stderr, "K3MMREQ win=%u model=%s inst=%d status=%d t_start_ms=%.3f t_end_ms=%.3f\n", k, s->name, p->g,
                    p->status, tt[0], tt[1]);
            pj[i] = pj[--npj];
        }
    }
end:
    pthread_mutex_lock(&g_pv_mu);
    g_pv_end = 1;
    pthread_cond_broadcast(&g_pv_cv);
    pthread_mutex_unlock(&g_pv_mu);
    free(jlast); free(jfirst); free(jst); free(pj); free(recs);
    int64_t vmax = 0;
    for (int q = 0; q < g_pv_npart; q++) if (g_pv_vfrozen[q] > vmax) vmax = g_pv_vfrozen[q];
    fprintf(stderr, "k3mm serve: periodic run ended at v=%.3f ms (latest partition)\n", vmax / 1e6);
}

int mbpi_mm_main(int argc, char **argv)
{
    const char *serve_spec = mbpi_argval(argc, argv, "--serve", NULL);
    if (!serve_spec && (serve_spec = mbpi_argval(argc, argv, "--serve-periodic", NULL))) g_pv = 1;
    if (serve_spec) { g_serve = 1; xws_take_stdout(); }
    g_pv_win_ms = atof(mbpi_argval(argc, argv, "--window-ms", "20"));
    walker_flags(argc, argv);
    const char *mf = mbpi_argval(argc, argv, "--models", NULL), *tf = mbpi_argval(argc, argv, "--tables", NULL);
    g_out = mbpi_argval(argc, argv, "--out", "mm");
    if (!mf) { fprintf(stderr, "k3mm: --models\n"); return 2; }
    const int vq = !strcmp(mbpi_argval(argc, argv, "--platform", "k3"), "vq");
    if (vq) xw_platform_vq(&g_pf);
    else xw_platform_k3(&g_pf);
    g_pf.place = place_hart;
    {
        char pb[256];
        snprintf(pb, sizeof pb, "%s", mbpi_argval(argc, argv, "--proxy-cpu", ""));
        for (char *sv, *c = strtok_r(pb, ",", &sv); c; c = strtok_r(NULL, ",", &sv)) {
            int h, cpu;
            if (sscanf(c, "%d:%d", &h, &cpu) == 2 && h >= 16 && h < MM_MAXH) g_pf.proxy_cpu[h] = (int16_t)cpu;
        }
    }
#ifdef XK_QNN
    g_qperf = mbpi_argval(argc, argv, "--qnn-perf", "burst");
    g_qpoll = atoi(mbpi_argval(argc, argv, "--qnn-poll-us", "9999"));
#endif
    xw_config cfg;
    xw_config_default(&cfg);
    cfg.tag = "k3mm";
    cfg.team_dyn = atoi(mbpi_argval(argc, argv, "--team-dyn", vq ? "1" : "0"));
    g_fifo = cfg.fifo = atoi(mbpi_argval(argc, argv, "--fifo", "0"));
    cfg.shed = atoi(mbpi_argval(argc, argv, "--shed", "0"));
#ifdef XK_HTP
    g_fb_cpu = atoi(mbpi_argval(argc, argv, "--htp-fb-cpu", "-1"));
    if (g_fb_cpu >= 0) { pthread_t ft; pthread_create(&ft, NULL, fb_thread, NULL); pthread_detach(ft); }
#endif
    g_ddpm_hoist = atoi(mbpi_argval(argc, argv, "--ddpm-hoist", "1"));
    g_dc_mix = atoi(mbpi_argval(argc, argv, "--dc-mix", "0"));
    g_cli_argc = argc; g_cli_argv = argv;
    g_poison = atoi(mbpi_argval(argc, argv, "--poison", "0"));
    cfg.spin_ns = (int64_t)(atof(mbpi_argval(argc, argv, "--spin-us", "20")) * 1e3);
    cfg.team_spin_ns = (int64_t)(atof(mbpi_argval(argc, argv, "--team-spin-us", "200")) * 1e3);
    cfg.breath_ns = cfg.fifo > 0 ? (int64_t)(atof(mbpi_argval(argc, argv, "--breath-ms", "50")) * 1e6) : 0;
    /* --walker-inline 1: one walker on the calling thread (Spike + pk builds have no clone()) */
    cfg.inline_single = atoi(mbpi_argval(argc, argv, "--walker-inline", "0"));
    for (int i = 0; i < argc; i++) if (!strcmp(argv[i], "--optime")) g_optime = 1;
    for (int i = 0; i < argc; i++) if (!strcmp(argv[i], "--units")) g_units = 1;
    cfg.grace_s = atof(mbpi_argval(argc, argv, "--grace-s", "5"));
    {
        FILE *f = fopen(mf, "r");
        if (!f) die("cannot open", mf);
        char line[4096];
        while (fgets(line, sizeof line, f))
            if (!strncmp(line, "model ", 6) && strstr(line, " qrun htp ")) g_htp_share = 1;
        rewind(f);
        while (fgets(line, sizeof line, f)) {
            if (!strncmp(line, "args ", 5)) {          /* A43d: args NAME COPIES TOK... (after the model line) */
                char *sv = NULL, *t = strtok_r(line + 5, " \t\n", &sv);
                if (!t) die("bad args line", mf);
                const int mi = ex_model_index(NULL, t);
                if (mi < 0 || strcmp(g_models[mi].name, t)) { fprintf(stderr, "k3mm: no model %s\n", t); exit(2); }
                mm_model *m = &g_models[mi];
                t = strtok_r(NULL, " \t\n", &sv);
                if (!t || strspn(t, "XAD*") != strlen(t) || strlen(t) >= sizeof m->xcopies) die("bad args copies", mf);
                snprintf(m->xcopies, sizeof m->xcopies, "%s", t);
                while ((t = strtok_r(NULL, " \t\n", &sv)) && m->xargc < 64) m->xargv[m->xargc++] = strdup(t);
                printf("MMARGS %s copies=%s n=%d\n", m->name, m->xcopies, m->xargc);
                continue;
            }
            if (!strncmp(line, "dc ", 3)) {            /* A43a: dc NAME MODE [OPS] (after the model line) */
                char nm[32], ops[512] = "";
                int mode;
                if (sscanf(line, "dc %31s %d %511s", nm, &mode, ops) < 2 || (mode != 16 && mode != 8)) die("bad dc line", mf);
                const int mi = ex_model_index(NULL, nm);
                if (mi < 0 || strcmp(g_models[mi].name, nm)) { fprintf(stderr, "k3mm: no model %s\n", nm); exit(2); }
                mm_model *m = &g_models[mi];
                if (m->ng && !have_dc()) die("dc line needs a plan-interpreter build with the direct-conv kernels (k3_dconv)", mf);
                m->dc = mode;
                if (g_dc_mix)                       /* A43c: the third copy's op arrays (A100 dc) */
                    for (int i = 0; i < m->ng; i++) {
                        m->g[i][2] = m->g[i][0];
                        m->g[i][2].ops = malloc(sizeof(mbpi_op) * (size_t)m->g[i][0].n_ops);
                        memcpy(m->g[i][2].ops, m->ops0[i], sizeof(mbpi_op) * (size_t)m->g[i][0].n_ops);
                    }
                snprintf(m->dc_ops, sizeof m->dc_ops, "%s", ops);
                printf("MMDC %s mode=%d ops=%s\n", nm, mode, ops[0] ? ops : "all");
                continue;
            }
            if (strncmp(line, "model ", 6)) continue;
            if (g_nmodels == MM_MAXM) die("too many models", mf);
            load_model(line);
        }
        fclose(f);
    }
    xw_exec ex = {
        .ctx = NULL, .model_index = ex_model_index, .model_for_kind = ex_model_for_kind,
        .check_entry = ex_check_entry, .thread_init = ex_thread_init, .prepare = ex_prepare,
        .after_prepare = ex_after_prepare, .cut_unsafe = ex_cut_unsafe, .run = ex_run,
        .table_report = ex_table_report,
    };
    /* tables */
    char buf[8192];
    snprintf(buf, sizeof buf, "%s", tf ? tf : "");
    int ntab = 0;
    for (char *s = strtok(buf, ","); s; s = strtok(NULL, ",")) ntab++;
    xw_table **tabs = calloc((size_t)ntab + 1, sizeof(xw_table *));
    snprintf(buf, sizeof buf, "%s", tf ? tf : "");
    int ti = 0;
    for (char *s = strtok(buf, ","); s; s = strtok(NULL, ",")) {
        xw_table_desc *d = xw_table_read_text(s, "k3mm");
        if (!d || !(tabs[ti++] = xw_table_bind(d, &ex, &g_pf, &cfg))) return 2;
    }
    /* the lane boost stays below the watchdog main thread (fifo + 10) */
    cfg.lane_boost = atoi(mbpi_argval(argc, argv, "--lane-boost", "1"));
    if (cfg.lane_boost < 1 || cfg.lane_boost > 9) { fprintf(stderr, "k3mm: --lane-boost must be 1-9\n"); return 2; }
    g_kinds = mbpi_argval(argc, argv, "--kinds", "");
    xw_hooks hk = {.ctx = NULL, .adjust_used = hk_adjust_used, .window = hk_window, .table_done = hk_table_done};
    if (g_serve) {
        if (ntab != 1 || (g_pv ? tabs[0]->d->hyper_ms <= 0 : tabs[0]->d->hyper_ms != 0)) {
            fprintf(stderr, "k3mm serve: one table, hyper_ms 0 (--serve) or > 0 (--serve-periodic)\n");
            return 2;
        }
        serve_load(serve_spec);
        g_sv_st = calloc((size_t)tabs[0]->d->nent, sizeof(int64_t));
        g_sv_en = calloc((size_t)tabs[0]->d->nent, sizeof(int64_t));
        g_sv_stat = calloc((size_t)tabs[0]->d->nent, sizeof(int16_t));
        if (g_pv) {
            pv_partitions(tabs[0]->d);
            hk.now = hk_pv_now;
            hk.entry_gate = hk_pv_gate;
            hk.entry_done = hk_pv_done;
            hk.drive = hk_pv_drive;
            hk.blocked = hk_pv_blocked;
        } else {
            hk.epoch_gate = hk_epoch_gate;
            hk.drive = hk_drive;
            hk.entry_done = hk_entry_done;
        }
    }
    const int rc = xw_run(tabs, ntab, &ex, &g_pf, &cfg, &hk);
    if (rc) return rc;
    if (mbpi_argval(argc, argv, "--dump", NULL)) {    /* the output of each model's last completed job */
        for (int i = 0; i < g_nmodels; i++) {
            mm_model *m = &g_models[i];
            if (m->type == MT_SYNTH) continue;
            char p[600];
            snprintf(p, sizeof p, "%s.%s.out", mbpi_argval(argc, argv, "--dump", NULL), m->name);
            FILE *f = fopen(p, "wb");
            if (!f) continue;
            if (m->type == MT_DDPM || m->type == MT_QDDPM) fwrite(m->x, 4, m->n, f);
#ifdef XK_QNN
            else if (m->type == MT_QRUN || m->type == MT_QSEQ) {
                xk_qnn_graph *q = m->qg[m->nq - 1];
                for (int o = 0; o < xk_qnn_nio(q, 1); o++) fwrite(xk_qnn_buf(q, 1, o), 1, xk_qnn_io_bytes(q, 1, o), f);
            }
#endif
            else if (m->type == MT_CHUNK) fwrite(m->x, 1, m->noise, f);
            else if (m->type == MT_HRUN || m->type == MT_GRUN) {
                for (int o = 0; o < m->xn_out; o++) {
                    void *b = malloc(m->xout_b[o]);
#ifdef XK_HTP
                    if (m->type == MT_HRUN) htp_get_output((htp_graph *)m->xg, o, b);
#endif
#ifdef XK_AOCL
                    if (m->type == MT_GRUN) xk_aocl_get_output((xk_aocl_graph *)m->xg, o, b);
#endif
                    fwrite(b, 1, m->xout_b[o], f);
                    free(b);
                }
            }
            else {
                mbpi_graph *G = &m->g[0][0];
                for (int o = 0; o < G->n_out; o++) fwrite(G->t[G->outputs[o]].data, 1, tb(G, G->outputs[o]), f);
            }
            fclose(f);
        }
    }
    if (g_optime)
        for (int i = 0; i < g_nmodels; i++)
            for (int k = 0; k < 3; k++) {
                mm_model *m = &g_models[i];
                if (!m->prepared[k] && !(m->qkind && k == (m->qkind & 1))) continue;
                for (int u = 0; u < m->nu; u++)
                    if (m->opcount[k][u])
                        printf("OPTIME %s %c %d %.3f %u\n", m->name, m->qkind ? kind_letter(m->qkind) : k == 2 ? 'D' : kind_letter(k), u,
                               m->optime[k][u] / (double)m->opcount[k][u] / 1e3, m->opcount[k][u]);
            }
    return 0;
}
