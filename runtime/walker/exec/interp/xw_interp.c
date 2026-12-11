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
 *           [--shed-class NODE:CLASS,...] [--defer 0|1] [--event NODE,...] [--event-deadline-ms 5000] [--spin-us 20] [--team-spin-us 200] [--grace-s 5] [--optime] [--units]
 *           [--platform k3|vq] ...
 *
 * Shedding (Q566, DESIGN.md "Shedding"): --shed defaults to 1 on --platform vq (0 elsewhere, as before). Shed classes:
 * --shed-class, else a models-file line `shed NAME CLASS` (after the model line), else 0 (protected) for diffusion
 * students and MPC models (ddpm / hddpm / gddpm / qddpm / gmpc), else the walker core's rate-monotonic rank.
 * Deferral and events (DESIGN.md 2.3b / 2.3c): --defer defaults to 1 on --platform vq (Q576); event work = --event
 * NODE,..., models-file `event NAME ...` lines (node or model names) and every asr model; never shed, carried across
 * tables, fails explicitly (status 4) after --event-deadline-ms.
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
#ifdef XK_GMPC
#include "gmpc.h"                   /* runtime/gpu_mpc: sampling-MPC rollout engine on the Adreno 623 (vq-concurrent) */
#include "gmpc_idx.h"
#endif
#ifdef XK_EMAP
#include "emap.h"                   /* runtime/emap: robot-centric elevation map (vq-newcomp; walker form vq-integ) */
#endif
#ifdef XK_CG
#include "xw_exec_codegen.h"   /* (hw-suite K1 v4) codegen nets in the interp walker (CG=<registry .c + objects>) */
const xw_codegen *xw_cg_lib(void);        /* xw_codegen_main.py --cli lib: the registry (setup on first call) */
void xw_cg_lib_dump(int k, FILE *f);      /* the last completed output of registry model k */
void xw_cg_lib_verify(void);              /* MODELBLASTER_VERIFY lines (instance 0 vs the build's golden) */
#endif
#ifdef XK_SPEECH
#include "xs_speech.h"              /* runtime/speech: Silero VAD + Whisper ASR (vq-newcomp; walker forms vq-integ) */
#endif
#ifdef XK_AOCL
#include "xw_gwarm.h"               /* vq-integ: GPU warm kernel (prewarm / keep-warm primitive) */
#endif
#ifdef XK_G16
#include "dlm16.h"                  /* harness_gpu16: own fp16 OpenCL DiffuseLoco student on the Adreno 623 (gddpm) */
#endif

#define MM_MAXH XW_MAXH
#define MM_MAXQ 16
enum { KIND_HTP = 2, KIND_GPU = 3 };
static xw_platform g_pf;            /* --platform k3 (default) | vq */
static char kind_letter(int k) { return g_pf.letter[k]; }
#define MM_MAXM 32
#ifdef XK_LLM
#include <math.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#define MM_G 8                      /* (hw-suite K1 walkcmd) graphs per model: llm = up to 7 layer groups + head */
#ifdef XW_INTERP_OLD_MB
#include "xw_wmap.h"                /* llm WMAP 1: weight blobs mapped from their files, raw pages dropped after prepare */
#endif
#else
#define MM_G 3
#endif
#define MM_MAXPRED 6

/* ---- time and futex: the walker OS layer (xw_os.h) --------------------------------------------------- */
static inline int64_t mm_now(void) { return xw_os_now_ns(); }
static inline void cpu_relax(void) { xw_os_relax(); }
static int fx_wait(_Atomic uint32_t *w, uint32_t v, int64_t timeout_ns) { return xw_os_wait32(w, v, timeout_ns) < 0 ? -1 : 0; }
static void fx_wake(_Atomic uint32_t *w) { xw_os_wake32(w); }
static inline void rt_breath(void) { xw_breath(); }

/* ---- models --------------------------------------------------------------------------------------- */
enum { MT_RUN, MT_DDPM, MT_CHUNK, MT_SYNTH, MT_QRUN, MT_QDDPM, MT_QSEQ, MT_HRUN, MT_GRUN, MT_ORT, MT_HDDPM, MT_HCHUNK, MT_GMPC, MT_GDDPM, MT_EMAP, MT_VAD, MT_ASR, MT_WARM, MT_SU, MT_CG, MT_LLM };
enum { U_OP, U_GLUE, U_SYNTH, U_QNN, U_XOP, U_ORT, U_GMPC, U_EMAP, U_VAD, U_ASR, U_WARM, U_SU, U_LLM };
enum { GL_RUN_IN, GL_DD_INIT, GL_DD_PRE, GL_DD_POST, GL_CH_VIN, GL_CH_PIN, GL_CH_SINIT, GL_CH_SPRE, GL_CH_SPOST, GL_Q_IN,
       GL_X_IN, GL_G_INIT, GL_W_OUT };
/* A9 (vsros sweep, 2026-11-29): own-kernel accelerator kinds. `model NAME hrun PLAN_PREFIX INPUT.bin` = the plan on the
 * htp kind (v75 NPU, harness_hexagon), `model NAME grun PLAN_PREFIX INPUT.bin` = the plan on the aocl kind (Adreno
 * OpenCL, harness_adreno). Units: the input glue, then one U_XOP per IR op; an entry's contiguous op units are issued as
 * one range (htp_enqueue_ops + htp_finish: one dspqueue message per run of NPU ops; xk_aocl_exec_ops), so a table may
 * cut a job at any op boundary of the accelerator plan. The NPU is one device: htp ranges of different lanes are
 * serialised by a process mutex (g_htp_mu: one range or op-range run at a time, never two lanes on the NPU at once).
 * vq-devices (2026-12-01): `model NAME hddpm PLAN_PREFIX WIN.bin SCHED.bin TEMB.bin [STEPS]` = a DDPM denoiser (the
 * DiffuseLoco student) on the htp kind: the ddpm glue of `ddpm` / `qddpm` (same arithmetic as harness_hexagon's
 * `htp ddpm`) around STEPS x the htp graph (one U_XOP per op, so a job can be cut at any op boundary of any step).
 * vq-gpu-f16 (2026-12-01): `model NAME gddpm WEIGHTS.w WIN.bin SCHED.bin TEMB.bin` = the DiffuseLoco student on the GPU kind
 * with our own fp16 OpenCL kernels (harness_gpu16 dlm16, -DXK_G16): units = the window glue, then one U_XOP per DDPM step;
 * contiguous step units run as one device range (dlm16_action_run: per step one persistent launch + the glue kernel on the
 * device, one blocking read per range; a launch whose two work-groups were not co-resident is recomputed by dlm16's
 * multi-kernel chain), so a table may cut a job between steps. Same window record / schedule / temb files as hddpm.
 * `env K=V ...` lines set (V empty: unset) process environment variables for the model lines after them (per-plan
 * htp flags such as HTP_Q8X / HTP_SDPA_HMX are read at htp_load / htp_prepare); the values stay set afterwards.
 * vq-concurrent (2026-12-02): `model NAME hchunk V_PREFIX P_PREFIX S_PREFIX OBS.bin TEMB.bin [STEPS]` = a SmolVLA action
 * chunk (vision, prefix, STEPS x flow-matching step) on the htp kind, the glue of harness_hexagon's `htp chunk` (same
 * arithmetic; first observation record of OBS.bin); one U_XOP per op of each of the three graphs, so a job can be cut at
 * any safe op boundary of any graph. --dump writes the chunk's actions (as `htp chunk --out` for that record). */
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
    mbpi_graph g[MM_G][3];            /* [graph][copy]: 0 = kind 0 (X100 / A78), 1 = kind 1 (A100 / A55), 2 = A100 dc
                                       (--dc-mix only); all share [.][0]'s tensors */
    mbpi_op *ops0[MM_G];              /* the unprepared op arrays (copied for the other copies) */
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
    void *su;                       /* (suite-ports) su model */
    int cgi;                        /* (hw-suite K1 v4) cg model: index in the linked codegen registry */
#ifdef XK_LLM
    struct mm_llm *llm;             /* (hw-suite K1 walkcmd) llm model state */
#endif
    void *xg;                       /* hrun: htp_graph *, grun: xk_aocl_graph * */
    void *xgs[3];                   /* hchunk: the vision / prefix / step htp graphs */
    uint8_t *xun3[3];               /* hchunk: their cut maps */
    float *xv;                      /* hchunk: step output (velocity) */
    void *gm, *gmw, *gmin;          /* gmpc: plan handle, warm handle (tiny plan), gmpc_input */
    float *gmnodes, *gmnodes0, *gmu0, *gmpatch;
    double *gmdev, *gmpre;          /* gmpc: per-plan device time / enqueue-to-first-kernel (ms) */
    long gmn;
    int gmcpu;                      /* vq-integ: gmpc on a CPU kind (NEON backend, sample groups over the entry's team) */
    int gmsplit;                    /* vq-integ2: gmpc split form NAME@S (GPU + the entry's CPU team, backend GMPC_SPLIT) */
    unsigned gmseed;                /* seed of the last plan (--dump) */
    void *gsv;                      /* vq-integ: board-in-the-loop serve state (gm_serve) */
    char *ihreq;                    /* k3-rocky: gmpc ih form: recorded py_plan requests (gm_ih_rec each), NULL otherwise */
    int ihn, ihP;                   /* their count, patch cells */
    size_t ihrec;                   /* bytes per request */
    float *ihall;                   /* outputs of the first ihn jobs: nodes K x 12 | u0 12 each (--dump NAME.all) */
    float *wlive;                   /* k3-rocky serve: the latest wire input (gmpc ih: one request record; emap: pose 16
                                       + depth W x H), NULL = canned inputs; set before the window that may run a job */
    int wlive_set;                  /* a wire input has been staged (until then a job runs on the canned inputs) */
    float *wsnap;                   /* gmpc ih: the job's copy of wlive (staging of a later window may overwrite wlive) */
    void *em;                       /* vq-integ: emap handle */
    float *emhdr, *emdep;           /* emap: frame headers (16 floats) and depth frames */
    int emW, emH, emnf, emn, emnpts;
    double emcx, emcy;
    void *sp;                       /* vq-integ: speech handle (vad / asr, xw_speech.cpp) */
    int spmode;                     /* vad: mode requested at a speech onset (-1 none) */
    float spthr;                    /* vad: speech threshold */
    int spon;                       /* vad: last chunk was speech */
    int spx;                        /* whisper-npu: asrn (NPU encoder path: unit 0 = mel, unit 1 = decode) */
    long spmel, spenc, spstale;     /* asrn: mel windows exported, encoder outputs delivered (wenc), stale decodes */
    int wlink;                      /* whisper-npu: wenc model -> its asrn model (-1: none) */
    long spnon;                     /* vad: onsets seen */
    uint8_t *xunsafe;               /* hrun / hddpm: per op i, the boundary before op i is unsafe when other graphs run
                                       between two ranges (htp_cut_unsafe reason bits, fused-neighbour advisory excluded) */
    int xn_in, xn_out;
    size_t xin_b[8], xout_b[8];
    int64_t insz;                   /* vq-offload: bytes of the input file (XW_INCYCLE: record r = job r % records) */
    long injob;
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

/* vq-offload: XW_INCYCLE=1: job j of a run / hrun / grun model reads input record j % records (multi-record input
 * files, e.g. 24 eval frames over 24 epochs; default: the first record, as before) */
static const uint8_t *in_rec(mm_model *m, size_t rb)
{
    static int cyc = -1;
    if (cyc < 0) cyc = getenv("XW_INCYCLE") && atoi(getenv("XW_INCYCLE"));
    if (!cyc || !rb || m->insz < (int64_t)(2 * rb)) return m->in;
    const long nrec = (long)(m->insz / (int64_t)rb);
    return m->in + (size_t)(m->injob++ % nrec) * rb;
}
/* k3-rocky periodic serve: a live-input job (gmpc / emap / ddpm on an f32 wire) waits here for its window's grant */
static void (*g_live_wait)(void);
/* the glue of the interpreter's drivers (cmd_run / ddpm_job / chunk_job), same arithmetic */
static void run_glue(mm_model *m, int id, int s)
{
    mbpi_graph *G = &m->g[0][0];
#ifdef XK_HTP
    if (m->type == MT_HDDPM) G = &((htp_graph *)m->xg)->g;     /* the htp graph's tensors live in its arena */
#endif
#ifdef XK_HTP
    if (m->type == MT_HCHUNK) {     /* vq-concurrent: htp chunk glue (htp_main.c cmd_chunk) */
        htp_graph *V = m->xgs[0], *P = m->xgs[1], *S = m->xgs[2];
        switch (id) {
        case GL_CH_VIN: memcpy(V->g.t[V->g.inputs[0]].data, m->in, m->pix); break;
        case GL_CH_PIN:
            memcpy(P->g.t[P->g.inputs[0]].data, V->g.t[V->g.outputs[0]].data, htp_tbytes(V, V->g.outputs[0]));
            memcpy(P->g.t[P->g.inputs[1]].data, m->in + m->pix, m->lang);
            memcpy(P->g.t[P->g.inputs[2]].data, m->in + m->pix + m->lang, m->state);
            break;
        case GL_CH_SINIT:
            memcpy(S->g.t[S->g.inputs[0]].data, P->g.t[P->g.outputs[0]].data, htp_tbytes(P, P->g.outputs[0]));
            memcpy(m->x, m->in + m->pix + m->lang + m->state, m->noise);
            break;
        case GL_CH_SPRE: {
            const size_t tsz = htp_tbytes(S, S->g.inputs[2]);
            memcpy(S->g.t[S->g.inputs[1]].data, m->x, m->noise);
            memcpy(S->g.t[S->g.inputs[2]].data, m->temb + (size_t)s * (tsz / 4), tsz);
            break;
        }
        case GL_CH_SPOST: {
            htp_get_output(S, 0, m->xv);
            const float dt = -1.0f / m->steps;
            for (size_t i = 0; i < m->noise / 4; i++) m->x[i] = m->x[i] + dt * m->xv[i];
            break;
        }
        }
        return;
    }
#endif
    switch (id) {
    case GL_RUN_IN: {
        if (g_poison)
            for (int i = 0; i < G->n_tensors; i++)
                if (G->t[i].kind == TK_BUF && G->t[i].data) memset(G->t[i].data, 0xff, tb(G, i));
        size_t rb = 0;
        for (int i = 0; i < G->n_in; i++) rb += tb(G, G->inputs[i]);
        const uint8_t *src = in_rec(m, rb);
        for (int i = 0; i < G->n_in; i++) {
            memcpy(G->t[G->inputs[i]].data, src, tb(G, G->inputs[i]));
            src += tb(G, G->inputs[i]);
        }
        break;
    }
    case GL_DD_INIT:
        if (m->type == MT_DDPM && m->wlive) {          /* k3-rocky serve: the latest record the host staged, copied into
                                                           the job's own buffer (a later window may restage wlive) */
            if (g_live_wait) g_live_wait();
            if (m->wlive_set) memcpy(m->win, m->wlive, (m->nc + m->n + (size_t)m->steps * m->n) * 4);
        }
        memcpy(m->type == MT_QDDPM ? (void *)m->qc : G->t[G->inputs[2]].data, m->win, m->nc * 4);
        memcpy(m->x, m->win + m->nc, m->n * 4);
        break;
    case GL_Q_IN:
        for (int i = 0; i < m->nstage; i++) memcpy(m->stage_dst[i], m->stage_src[i], m->stage_n[i]);
        break;
    case GL_W_OUT:                  /* whisper-npu: wenc output -> its asrn model's external encoder output */
#if defined(XK_SPEECH) && defined(XK_HTP)
        if (m->wlink >= 0) {
            mm_model *a = &g_models[m->wlink];
            htp_get_output((htp_graph *)m->xg, 0, xs_asr_enc_out(a->sp));
            a->spenc = a->spmel;
        }
#endif
        break;
    case GL_X_IN: {
        size_t rb = 0;
        for (int i = 0; i < m->xn_in; i++) rb += m->xin_b[i];
        const uint8_t *src = in_rec(m, rb);
#ifdef XK_SPEECH
        if (m->wlink >= 0) src = (const uint8_t *)xs_asr_enc_in(g_models[m->wlink].sp);    /* wenc: the asrn mel window */
#endif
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
#ifdef XK_HTP
        /* vq-dlm-resident: HTP_HOIST=1 at the model's prepare: steps >= 1 run the hoisted op table (byte-identical) */
        if (m->type == MT_HDDPM) htp_hoist_pre((htp_graph *)m->xg, s, (int)cc[0]);
#endif
        break;
    }
#ifdef XK_G16
    case GL_G_INIT:
        dlm16_action_begin((dlm16_ctx *)m->xg, m->win);
        break;
#endif
    case GL_DD_POST: {
        const double *cc = m->sch + s * 6;
#ifdef XK_HTP
        if (m->type == MT_HDDPM) htp_hoist_post((htp_graph *)m->xg, s, (int)cc[0]);
#endif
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
#ifdef XK_HTP
/* the htp host runtime is single threaded (one dspqueue, one in-flight range): lanes take turns per range */
static pthread_mutex_t g_htp_mu = PTHREAD_MUTEX_INITIALIZER;
static int64_t g_htp_held_ns;       /* time inside the mutex (NPU ranges incl. host-side fallback ops) */
static uint64_t g_htp_ranges;
#endif
static void run_xops(mm_model *m, int gi, int i0, int i1)
{
#ifdef XK_HTP
    if (m->type == MT_HRUN || m->type == MT_HDDPM || m->type == MT_HCHUNK) {
        htp_graph *G = (htp_graph *)(m->type == MT_HCHUNK ? m->xgs[gi] : m->xg);
        pthread_mutex_lock(&g_htp_mu);
        const int64_t h0 = mm_now();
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
        g_htp_held_ns += mm_now() - h0;
        g_htp_ranges++;
        pthread_mutex_unlock(&g_htp_mu);
    }
#endif
#ifdef XK_AOCL
    if (m->type == MT_GRUN) xk_aocl_exec_ops((xk_aocl_graph *)m->xg, i0, i1);
#endif
#ifdef XK_G16
    if (m->type == MT_GDDPM && dlm16_action_run((dlm16_ctx *)m->xg, i0, i1, m->x)) {
        fprintf(stderr, "k3mm: %s gddpm run failed\n", m->name); _exit(5);
    }
#endif
    (void)m; (void)gi; (void)i0; (void)i1;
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
#ifdef XK_GMPC
typedef struct { void (*body)(void *, int, int); void *arg; } gm_job;
static void gm_range(void *ctx, int64_t i0, int64_t i1, int wid) { (void)wid; gm_job *j = ctx; j->body(j->arg, (int)i0, (int)i1); }
static void gm_par(void *team, int n, void (*body)(void *, int, int), void *arg)
{   /* vq-integ: gmpc CPU sample groups over the entry's walker team (fork-join; same arithmetic for any split) */
    gm_job j = {body, arg};
    xw_team_parallel((xw_team *)team, n, 1, gm_range, &j);
}
static void gmpc_one(mm_model *m, void *h, double *dev, double *pre)
{
    gmpc_input *in = m->gmin;
    memcpy(m->gmnodes, m->gmnodes0, sizeof(float) * (size_t)m->steps * 12);
    in->seed = (unsigned)(1000 + m->nexec);
    if (h == m->gm) m->gmseed = in->seed;
    if (m->gmcpu) gmpc_cpu_set_par(h, gm_par, mbpi_cur_team);
    gmpc_output o = {m->gmnodes, m->gmu0, NULL, 0, 0, 0, 0, 0, 0, 0};
    if (gmpc_plan(h, in, &o)) { fprintf(stderr, "k3mm: %s gmpc plan failed\n", m->name); _exit(5); }
    if (dev) *dev = o.t_dev_ms;
    if (pre) *pre = o.t_pre_ms;
}
#endif
#ifdef XK_GMPC
/* vq-integ board-in-the-loop (2026-12-02): GMPC_SERVE=<model name> at load makes that gmpc model take its plan inputs
 * from a host simulator over fds GMPC_SERVE_FDIN / GMPC_SERVE_FDOUT (default 3 / 4: the arbiter ssh session's stdin /
 * stdout, the walker's own stdout redirected to a log). A reader thread queues requests with their arrival time
 * (CLOCK_MONOTONIC); each job of the model takes the oldest request (waiting for one if none has arrived), plans and
 * replies with the board-side times. GMPC_KEEPWARM_MS > 0: while a job waits for a request, a GPU warm kernel
 * (xw_gwarm, GMPC_KEEPWARM_US long, not waited for) is flushed whenever the GPU has been idle that long.
 * Request  (little endian): u32 magic 0x434d5047 'GPMC', u32 seq, i32 K (= hnode + 1), i32 nd (iterations, 0 = the
 *          model's), u32 seed, i32 n (patch side), f32 state[37], f32 cx, cy, vx, wz, heading, t0, f32 nodes[K x 12],
 *          f32 patch[n x n]; magic 0x45534f4c 'LOSE' alone ends the session (the run stops and drains).
 * Reply:   u32 magic 0x52504d47 'GMPR', u32 seq, f32 nodes[K x 12], f32 u0[12], f64 lat_ms (arrival -> plan done),
 *          f64 exec_ms (job start -> done), f64 wait_ms (arrival -> job start), f64 dev_ms (GPU device time),
 *          f64 t_arrival_ns, f64 t_done_ns (board clock). */
typedef struct gm_req { uint32_t seq; int32_t nd; uint32_t seed; int64_t t_arr; float *st, *cmd, *nodes, *patch; struct gm_req *next; } gm_req;
typedef struct {
    int fin, fout, K, n, eof;
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    gm_req *head, *tail;
    double kw_ms, kw_us;
    long served;
    int64_t last_gpu;
    _Atomic int pending;            /* vq-integ2: requests queued (read without the mutex by the team spin) */
    double ts_on_us, ts_off_us;     /* vq-integ2: split form: team spin while waiting (GMPC_SERVE_TEAMSPIN_US on / off duty) */
    long tspins;
} gm_serve;
static int gm_rd(int fd, void *p, size_t n)
{
    char *c = p;
    while (n) { const ssize_t k = read(fd, c, n); if (k <= 0) return -1; c += k; n -= (size_t)k; }
    return 0;
}
static void gm_wr(int fd, const void *p, size_t n)
{
    const char *c = p;
    while (n) { const ssize_t k = write(fd, c, n); if (k <= 0) { fprintf(stderr, "k3mm: gmpc serve: write failed\n"); _exit(6); } c += k; n -= (size_t)k; }
}
static void *gm_reader(void *arg)
{
    gm_serve *S = arg;
    for (;;) {
        uint32_t h[2];
        if (gm_rd(S->fin, h, 8)) break;
        if (h[0] == 0x45534f4cu) break;
        int32_t hh[4];
        if (h[0] != 0x434d5047u || gm_rd(S->fin, hh, 16)) { fprintf(stderr, "k3mm: gmpc serve: bad request header\n"); break; }
        const int K = hh[0], n = hh[3];
        if (K != S->K || n != S->n) { fprintf(stderr, "k3mm: gmpc serve: request K %d n %d, model K %d n %d\n", K, n, S->K, S->n); break; }
        gm_req *r = calloc(1, sizeof *r);
        r->seq = h[1]; r->nd = hh[1]; r->seed = (uint32_t)hh[2];
        r->st = malloc(37 * 4); r->cmd = malloc(6 * 4); r->nodes = malloc((size_t)K * 48); r->patch = malloc((size_t)n * n * 4);
        if (gm_rd(S->fin, r->st, 37 * 4) || gm_rd(S->fin, r->cmd, 6 * 4) || gm_rd(S->fin, r->nodes, (size_t)K * 48) ||
            gm_rd(S->fin, r->patch, (size_t)n * n * 4)) { fprintf(stderr, "k3mm: gmpc serve: short request\n"); break; }
        r->t_arr = mm_now();
        pthread_mutex_lock(&S->mu);
        if (S->tail) S->tail->next = r; else S->head = r;
        S->tail = r;
        atomic_fetch_add(&S->pending, 1);
        pthread_cond_signal(&S->cv);
        pthread_mutex_unlock(&S->mu);
    }
    pthread_mutex_lock(&S->mu);
    S->eof = 1;
    atomic_fetch_add(&S->pending, 1);
    pthread_cond_broadcast(&S->cv);
    pthread_mutex_unlock(&S->mu);
    printf("GMPCSERVE session ended after %ld plans\n", S->served);
    xw_stop_request();
    return NULL;
}
static void gm_serve_open(mm_model *m, int K, int n)
{
    gm_serve *S = calloc(1, sizeof *S);
    S->fin = getenv("GMPC_SERVE_FDIN") ? atoi(getenv("GMPC_SERVE_FDIN")) : 3;
    S->fout = getenv("GMPC_SERVE_FDOUT") ? atoi(getenv("GMPC_SERVE_FDOUT")) : 4;
    S->K = K; S->n = n;
    S->kw_ms = getenv("GMPC_KEEPWARM_MS") ? atof(getenv("GMPC_KEEPWARM_MS")) : 0;
    S->kw_us = getenv("GMPC_KEEPWARM_US") ? atof(getenv("GMPC_KEEPWARM_US")) : 300;
    /* vq-integ2: split form (NAME@S): the CPU team spins while the job waits for a request, ON us spinning then OFF us
     * waiting (the board cannot see the host's next release, so this stands in for the table runs' 3 ms team prewake;
     * the off part keeps every core below the RT throttling share: the helpers spin --team-spin-us (200) of every off
     * part too, so with 600 / 200 they never slept, hit the 95 % RT share and were throttled for 50 ms per second (12-42 ms
     * plan outliers in a smoke session). GMPC_SERVE_TEAMSPIN_US=ON[,OFF], default 500,500 (helpers busy ~70 %);
     * 0 = off (the team sleeps between plans, as the CPU form) */
    S->ts_on_us = 0; S->ts_off_us = 500;
    if (m->gmsplit) {
        const char *e = getenv("GMPC_SERVE_TEAMSPIN_US");
        S->ts_on_us = e ? atof(e) : 500;
        if (e && strchr(e, ',')) S->ts_off_us = atof(strchr(e, ',') + 1);
    }
#ifdef XK_AOCL
    if (S->kw_ms > 0 && xw_gwarm_init()) S->kw_ms = 0;
#endif
    pthread_mutex_init(&S->mu, NULL);
    pthread_cond_init(&S->cv, NULL);
    m->gsv = S;
    pthread_create(&S->th, NULL, gm_reader, S);
    printf("GMPCSERVE %s fds %d/%d K=%d n=%d keepwarm_ms=%.1f keepwarm_us=%.0f teamspin_us=%.0f,%.0f\n", m->name, S->fin, S->fout, K, n,
           S->kw_ms, S->kw_us, S->ts_on_us, S->ts_off_us);
}
typedef struct { gm_serve *S; int64_t until; } gm_tspin;
static void gm_tspin_body(void *ctx, int64_t i0, int64_t i1, int wid)
{   /* vq-integ2: every team worker spins until a request is queued or the slice ends */
    (void)i0; (void)i1; (void)wid;
    const gm_tspin *t = ctx;
    while (!atomic_load_explicit(&t->S->pending, memory_order_acquire) && mm_now() < t->until) xw_os_relax();
}
static void gm_serve_job(mm_model *m)
{
    gm_serve *S = m->gsv;
    pthread_mutex_lock(&S->mu);
    while (!S->head && !S->eof) {
        struct timespec ts;
        long wait_ns = 1000000;
        xw_team *T = mbpi_cur_team;
        if (S->ts_on_us > 0 && T && xw_team_size(T) > 1) {        /* vq-integ2: split form: spin the team, then a short wait */
            pthread_mutex_unlock(&S->mu);
#ifdef XK_GMPC
            gmpc_prewake(m->gm);         /* the split's GPU proxy spins too (fresh budget) */
#endif
            gm_tspin t = {S, mm_now() + (int64_t)(S->ts_on_us * 1e3)};
            xw_team_parallel(T, xw_team_size(T), 1, gm_tspin_body, &t);
            S->tspins++;
            pthread_mutex_lock(&S->mu);
            if (S->head || S->eof) break;
            wait_ns = (long)(S->ts_off_us * 1e3);
        }
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += wait_ns; while (ts.tv_nsec >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
        pthread_cond_timedwait(&S->cv, &S->mu, &ts);
#ifdef XK_AOCL
        if (S->kw_ms > 0 && !S->head && mm_now() - S->last_gpu > (int64_t)(S->kw_ms * 1e6)) {   /* keep-warm while idle */
            pthread_mutex_unlock(&S->mu);
            xw_gwarm_run(S->kw_us, 0);
            S->last_gpu = mm_now();
            pthread_mutex_lock(&S->mu);
        }
#endif
    }
    gm_req *r = S->head;
    if (r) { S->head = r->next; if (!S->head) S->tail = NULL; atomic_fetch_sub(&S->pending, 1); }
    pthread_mutex_unlock(&S->mu);
    if (!r) return;                     /* session over: the run is stopping */
    const int64_t t0 = mm_now();
    gmpc_input in = *(gmpc_input *)m->gmin;
    in.state = r->st; in.patch = r->patch;
    in.cx = r->cmd[0]; in.cy = r->cmd[1]; in.vx = r->cmd[2]; in.wz = r->cmd[3]; in.heading = r->cmd[4]; in.t0 = r->cmd[5];
    in.seed = r->seed; in.ndiffuse = r->nd;
    float u0[12];
    gmpc_output o = {r->nodes, u0, NULL, 0, 0, 0, 0, 0, 0, 0};
    if (m->gmcpu) gmpc_cpu_set_par(m->gm, gm_par, mbpi_cur_team);
    if (gmpc_plan(m->gm, &in, &o)) { fprintf(stderr, "k3mm: %s gmpc plan failed\n", m->name); _exit(5); }
    const int64_t t1 = mm_now();
    S->last_gpu = t1;
    const uint32_t h[2] = {0x52504d47u, r->seq};
    const double tm[6] = {(t1 - r->t_arr) / 1e6, (t1 - t0) / 1e6, (t0 - r->t_arr) / 1e6, o.t_dev_ms, (double)r->t_arr, (double)t1};
    gm_wr(S->fout, h, 8); gm_wr(S->fout, r->nodes, (size_t)S->K * 48); gm_wr(S->fout, u0, 48); gm_wr(S->fout, tm, sizeof tm);
    if (m->gmn < 200000) { m->gmdev[m->gmn] = o.t_dev_ms; m->gmpre[m->gmn] = tm[0]; m->gmn++; }
    memcpy(m->gmnodes, r->nodes, (size_t)S->K * 48); memcpy(m->gmu0, u0, 48); m->gmseed = r->seed;
    S->served++;
    free(r->st); free(r->cmd); free(r->nodes); free(r->patch); free(r);
}
#endif
#ifdef XK_GMPC
/* k3-rocky: one py_plan of the loco-hybrid runner (gmpc_py_shim2.c) on a request record: f32 state[37], patch[P],
 * cx cy vx wz heading t0, u32 seed, i32 nd, f32 nodes[K x 12] (gmpc_serve's PLAN payload without the handle); the
 * sample groups over the entry's team. nodes in / out, u0 out. */
static void gm_ih_plan(mm_model *m, const char *rec, float *nodes, float *u0)
{
    const float *st = (const float *)rec, *patch = st + 37, *c = patch + m->ihP;
    gmpc_input in;
    memset(&in, 0, sizeof in);
    in.state = st; in.patch = patch; in.cx = c[0]; in.cy = c[1]; in.vx = c[2]; in.wz = c[3]; in.heading = c[4]; in.t0 = c[5];
    memcpy(&in.seed, c + 6, 4); memcpy(&in.ndiffuse, c + 7, 4);
    memcpy(nodes, c + 8, (size_t)m->steps * 48);
    gmpc_output o;
    memset(&o, 0, sizeof o);
    o.nodes = nodes; o.u0 = u0;
    gmpc_cpu_set_par(m->gm, gm_par, mbpi_cur_team);
    if (gmpc_plan(m->gm, &in, &o)) { fprintf(stderr, "k3mm: %s gmpc plan failed\n", m->name); _exit(5); }
    m->gmseed = in.seed;
}
#endif
/* k3-rocky periodic serve: a live-input job waits until the window holding its virtual start was granted (its inputs
 * staged); an entry can pass its gate in window k, wait on its predecessor and start in k + 1 (set by the serve) */
static void run_gmpc(mm_model *m)
{
#ifdef XK_GMPC
    if (m->gsv) { gm_serve_job(m); m->nexec++; return; }
    if (m->ihreq && m->wlive) {                    /* k3-rocky serve: the latest request the host staged */
        if (g_live_wait) g_live_wait();
    }
    if (m->ihreq && m->wlive && m->wlive_set) {
        if (!m->wsnap) m->wsnap = malloc(m->ihrec);
        memcpy(m->wsnap, m->wlive, m->ihrec);
        gm_ih_plan(m, (const char *)m->wsnap, m->gmnodes, m->gmu0);
        m->nexec++;
        return;
    }
    if (m->ihreq) {                     /* k3-rocky ih form: the recorded requests in order, wrapping past the first (the
                                           runner's cold-start plan, Ndiffuse x 2, is replayed once) */
        const int i = m->nexec < (uint64_t)m->ihn || m->ihn < 2 ? (int)(m->nexec % (uint64_t)m->ihn)
                                                                : 1 + (int)((m->nexec - 1) % (uint64_t)(m->ihn - 1));
        gm_ih_plan(m, m->ihreq + m->ihrec * (size_t)i, m->gmnodes, m->gmu0);
        if (m->nexec < (uint64_t)m->ihn) {
            float *a = m->ihall + (size_t)i * (m->steps * 12 + 12);
            memcpy(a, m->gmnodes, (size_t)m->steps * 48); memcpy(a + m->steps * 12, m->gmu0, 48);
        }
        m->nexec++;
        return;
    }
    double dv = 0, pr = 0;
    gmpc_one(m, m->gm, &dv, &pr);
    if (m->gmn < 200000) { m->gmdev[m->gmn] = dv; m->gmpre[m->gmn] = pr; m->gmn++; }
#endif
    m->nexec++;
}

#ifdef XK_HTP
static void htp_init_once(void);
#endif
/* ---- vq-integ (2026-12-02): emap, speech, warm units ------------------------------------------------------------- */
static void run_emap(mm_model *m)
{
#ifdef XK_EMAP
    const int i = (int)(m->nexec % (uint64_t)m->emnf);
    if (m->wlive && g_live_wait) g_live_wait();
    const int live = m->wlive && m->wlive_set;     /* k3-rocky serve: the latest frame the host staged */
    const float *h = live ? m->wlive : m->emhdr + 16 * i;
    emap_pose p;
    memcpy(p.base, h, 12); memcpy(p.cam_t, h + 3, 12); memcpy(p.cam_R, h + 6, 36); p.fallback = h[15];
    memcpy(emap_depth(m->em), live ? m->wlive + 16 : m->emdep + (size_t)m->emW * m->emH * i, sizeof(float) * (size_t)m->emW * m->emH);
    emap_out o;
    if (emap_update(m->em, &p, &o)) { fprintf(stderr, "k3mm: %s emap update failed\n", m->name); _exit(5); }
    m->emnpts = o.npts; m->emcx = o.cx; m->emcy = o.cy;
    m->steps = i;                       /* frame index of the last update (--dump) */
    m->x = (float *)o.filled; m->xv = (float *)o.cost; m->qx = (float *)o.fmax;
#endif
    m->nexec++;
}
static void run_vad(mm_model *m)
{
#ifdef XK_SPEECH
    int ch;
    const float p = xs_vad_step(m->sp, &ch);
    /* onset: the first chunk >= threshold after a quiet chunk; optional mode request (proactive arm: voice onset) */
    const int sp = p >= m->spthr;
    if (sp && !m->spon) {
        m->spnon++;
        if (m->spmode >= 0) xw_mode_request(m->spmode, 1);
    }
    m->spon = sp;
#endif
    m->nexec++;
}
static void run_asr(mm_model *m, int kind, int arg)
{
#ifdef XK_SPEECH
    xw_team *T = mbpi_cur_team;
    const int nt = T ? xw_team_size(T) : 1;
    int cpus[XW_MAXH], nc = 0;
    if (T) for (int w = 0; w < nt && nc < XW_MAXH; w++) { const int hh = xw_team_hart(T, w); if (hh >= 0) cpus[nc++] = g_pf.cpu_of_hart[hh]; }
    /* vq-rt-gantt: the ASR is a long best-effort job (0.5 s on the A78C x4). Run at SCHED_FIFO (the walker's), its whisper.cpp
     * threads kept four CPUs RT-busy for 0.5 s and the NPU proxy (FIFO, CPU 7) stalled 363 ms (RT runtime borrowed across
     * CPUs, board run r14): the job drops to SCHED_OTHER for whisper_full (its threads inherit it) and restores the policy.
     * XW_ASR_RT=1 keeps the walker's policy. */
    struct sched_param sp0, sp1 = {0};
    int pol0 = SCHED_OTHER;
    const int demote = !getenv("XW_ASR_RT") && !pthread_getschedparam(pthread_self(), &pol0, &sp0) && pol0 != SCHED_OTHER;
    if (demote) pthread_setschedparam(pthread_self(), SCHED_OTHER, &sp1);
    int rc;
    if (!m->spx) rc = xs_asr_run(m->sp, nt, nc ? cpus : NULL, nc);
    else if (arg == 1) {            /* whisper-npu asrn unit 0: log-mel + the encoder input window (wenc reads it) */
        rc = xs_asr_mel(m->sp, nt, nc ? cpus : NULL, nc);
        m->spmel++;
    } else {                        /* asrn unit 1: whisper.cpp decode on the wenc output (external-encoder hook) */
        if (m->spenc != m->spmel) m->spstale++;      /* the encoder output is not this command's: counted (ASRNPU line) */
        rc = xs_asr_run_ext(m->sp, nt, nc ? cpus : NULL, nc);
    }
    if (demote) pthread_setschedparam(pthread_self(), pol0, &sp0);
    if (rc) { fprintf(stderr, "k3mm: %s whisper %s failed\n", m->name, m->spx && arg == 1 ? "mel" : "whisper_full"); _exit(5); }
#else
    (void)arg;
#endif
    (void)kind;
    m->nexec++;
}
static void warm_spin(void *ctx, int64_t i0, int64_t i1, int wid)
{
    (void)i1; (void)wid; (void)i0;
    const int64_t t = mm_now() + *(const int64_t *)ctx;
    while (mm_now() < t) xw_os_relax();
}
static void run_warm(mm_model *m, int kind)
{
    /* the warm primitive: GPU = a spin kernel of about m->n us (blocking), NPU = early-wakeup packet (the DSP keeps
     * polling m->n us), CPU = every team member spins m->n us (DCVS up, out of idle) */
    if (kind == KIND_GPU) {
#ifdef XK_AOCL
        xw_gwarm_run((double)m->n, 1);
#endif
    } else if (kind == KIND_HTP) {
#ifdef XK_HTP
        htp_init_once();
        pthread_mutex_lock(&g_htp_mu);
        htp_early_wakeup((uint32_t)m->n);
        pthread_mutex_unlock(&g_htp_mu);
#endif
    } else {
        int64_t ns = (int64_t)m->n * 1000;
        xw_team *T = mbpi_cur_team;
        if (T && xw_team_size(T) > 1) xw_team_parallel(T, xw_team_size(T), 1, warm_spin, &ns);
        else warm_spin(&ns, 0, 1, 0);
    }
    m->nexec++;
}
#ifdef XK_SU
#include "su.h"   /* suite-ports: libsuite_units (gmpc k1gen, emap K1, imu_ekf, vio_fe, map_backend): `model NAME su SPEC` */
typedef struct { void (*body)(void *, int, int); void *arg; } su_job;
static void su_range(void *ctx, int64_t i0, int64_t i1, int wid) { (void)wid; su_job *j = ctx; j->body(j->arg, (int)i0, (int)i1); }
static void su_par_xw(void *pctx, int n, void (*body)(void *, int, int), void *arg)
{
    (void)pctx;
    xw_team *T = mbpi_cur_team;
    xw_breath();
    if (!T || xw_team_size(T) < 2 || n < 2) { body(arg, 0, n); return; }
    su_job j = {body, arg};
    xw_team_parallel(T, n, 1, su_range, &j);
}
static void su_breath_xw(void) { xw_breath(); }
static void run_su(mm_model *m, int u)
{
    xw_team *T = mbpi_cur_team;
    su_set_par(su_par_xw, NULL, T ? xw_team_size(T) : 1);
    if (su_run(m->su, u)) { fprintf(stderr, "k3mm: %s su unit %d failed\n", m->name, u); _exit(5); }
    m->nexec++;
}
#endif
#ifdef XK_LLM
/* ---- (hw-suite K1 walkcmd, 2026-12-04) llm model: port of the suite-ports K3 walker's (ModelBlaster 9cfaf7e3 mb_interp_mm.c)
 * model NAME llm ATTN ROWQ DIR PROMPTS.bin EMB16.bin STOP.bin KV_PREFIX NCALLS [HEAD_DIM KV_HEADS [WMAP]]
 *     the Qwen2.5 parser of `mb-interp llm` (DIR/g<i>, DIR/head; same files and host loop) as a walker job: one job = one
 *     command of the next utterance (cycling) = NCALLS calls (call 0 = the utterance prefill at position P, then greedy
 *     decode steps; no stop: the fixed-length command), each call = G group units + 1 head unit (a unit = the whole graph, its
 *     ops one by one with the RT breath). HEAD_DIM / KV_HEADS: 128 / 2 (1.5B, default) or 64 / 2 (0.5B).
 *     KV_PREFIX: the prefix cache files KV_PREFIX.g<i>.bin (`mb-interp llm --kv-out`), or '-': the walker prefills the P
 *     prefix ids itself (ceil(P / T) calls of the groups, the mb-interp llm prefix loop) on the first prepared copy, at prepare
 *     time (before the run; the K1 plan interpreter has no `llm --kv-out`). EMB16.bin is mapped (mmap, read-only).
 *     The model's graphs are prepared only for the kinds its table entries use (one packed copy for a cluster-0-only parser).
 *     WMAP 1 (opt-in, default 0): every graph's weight blob is re-pointed at a read-only mapping of its file after the load
 *     (xw_wmap.h; same bytes, checked) and its raw pages are dropped once the model is prepared (and prefilled); raw readers fault
 *     them back from the file (the form of ModelBlaster suite-ports 1200f444 --wmap). Outputs are unchanged by construction.
 *     --dump: int32 utterance index, then the NCALLS greedy tokens of the last job; MM_LLM_TRACE=1: LLMJOB lines per job. */
typedef struct mm_llm {
    int ng, T, S, N, d, kvd, half, V, ncalls, P, nutt, utt, pos, tok, n, kvready, wmap, released;
    float *cos, *sin, *bias, *logits;
    const uint16_t *emb;
    int *pr;
    const int **ustart;
    int *gen;
    uint64_t jobs;
    char kvp[512];
} mm_llm;
static float llm_h2f(uint16_t h) { _Float16 v; memcpy(&v, &h, 2); return (float)v; }
static float *llm_gin(mbpi_graph *g, int i) { return (float *)g->t[g->inputs[i]].data; }
static float *llm_gout(mbpi_graph *g, int i) { return (float *)g->t[g->outputs[i]].data; }
/* host glue of one call (mb_interp.c llm_step): embeddings of the call's rows, rope cos / sin at pos, causal bias */
static void llm_host(mm_model *m, const int *ids, int n, int pos)
{
    mm_llm *L = m->llm;
    const int T = L->T, S = L->S, d = L->d, half = L->half;
    float *x = llm_gin(&m->g[0][0], 0);
    for (int r = 0; r < T; r++) {
        const uint16_t *e = L->emb + (size_t)ids[r < n ? r : n - 1] * d;
        for (int c = 0; c < d; c++) x[(size_t)r * d + c] = llm_h2f(e[c]);
    }
    for (int r = 0; r < T; r++)
        for (int i = 0; i < half; i++) {
            float inv = 1.0f / powf(1.0e6f, (float)(2 * i) / (float)(2 * half));
            float a = (float)(pos + r) * inv;
            L->cos[r * half + i] = cosf(a);
            L->sin[r * half + i] = sinf(a);
        }
    for (int r = 0; r < T; r++) {
        float *b = L->bias + (size_t)r * (S + T);
        for (int j = 0; j < S; j++) b[j] = j < pos ? 0.0f : -INFINITY;
        for (int j = 0; j < T; j++) b[S + j] = j <= r ? 0.0f : -INFINITY;
    }
}
/* group gi of the current call on copy `kind`: inputs, the graph (op by op, RT breath), the n real rows' K / V into the cache */
static void llm_group(mm_model *m, int kind, int gi)
{
    mm_llm *L = m->llm;
    const int T = L->T, half = L->half, S = L->S;
    mbpi_graph *G = &m->g[gi][kind];
    if (gi) memcpy(llm_gin(G, 0), llm_gout(&m->g[gi - 1][kind], 0), (size_t)T * L->d * 4);
    memcpy(llm_gin(G, 2), L->cos, (size_t)T * half * 4);
    memcpy(llm_gin(G, 3), L->sin, (size_t)T * half * 4);
    memcpy(llm_gin(G, 4), L->bias, (size_t)T * (S + T) * 4);
    for (int i = 0; i < G->n_ops; i++) { mbpi_run_ops(G, i, i + 1); rt_breath(); }
    float *kv = llm_gin(G, 1);
    const float *kn = llm_gout(G, 1);
    for (int l = 0; l < 2 * L->N; l++)
        memcpy(kv + ((size_t)l * S + L->pos) * L->kvd, kn + (size_t)l * T * L->kvd, (size_t)L->n * L->kvd * 4);
}
static void prepare_model(mm_model *m, int kind);
/* unit u of a job: call c = u / (ng + 1), graph gi = u % (ng + 1) (gi == ng: the head) */
static void run_llm(mm_model *m, int kind, int u)
{
    mm_llm *L = m->llm;
    if (!m->prepared[kind]) {                       /* a kind the bind check did not see (should not happen): prepare late */
        fprintf(stderr, "k3mm: llm %s: late prepare of kind %d\n", m->name, kind);
        prepare_model(m, kind);
    }
    const int c = u / (L->ng + 1), gi = u % (L->ng + 1);
    if (u == 0) {                                   /* a new command: the next utterance from position P */
        L->utt = (int)(L->jobs % (uint64_t)L->nutt);
        L->pos = L->P;
    }
    if (gi == 0) {
        if (c == 0) {
            const int n = L->ustart[L->utt][0];
            L->n = n < L->T ? n : L->T;             /* utterances fit one T-row call (checked at load) */
            llm_host(m, L->ustart[L->utt] + 1, L->n, L->pos);
        } else {
            L->n = 1;
            llm_host(m, &L->tok, 1, L->pos);
        }
    }
    if (gi < L->ng) { llm_group(m, kind, gi); m->nexec++; return; }
    mbpi_graph *H = &m->g[L->ng][kind];
    memcpy(llm_gin(H, 0), llm_gout(&m->g[L->ng - 1][kind], 0) + (size_t)(L->n - 1) * L->d, (size_t)L->d * 4);
    for (int i = 0; i < H->n_ops; i++) { mbpi_run_ops(H, i, i + 1); rt_breath(); }
    const float *lg;
    if (H->n_out == 1) lg = llm_gout(H, 0);
    else {
        size_t o = 0;
        for (int i = 0; i < H->n_out; i++) {
            const size_t nb = tb(H, H->outputs[i]);
            memcpy((uint8_t *)L->logits + o, llm_gout(H, i), nb);
            o += nb;
        }
        lg = L->logits;
    }
    int b = 0;                                      /* first maximum, as llm_argmax */
    for (int i = 1; i < L->V; i++) if (lg[i] > lg[b]) b = i;
    L->tok = b;
    L->gen[c] = b;
    L->pos += L->n;
    m->nexec++;
    if (c == L->ncalls - 1) {
        if (getenv("MM_LLM_TRACE")) {               /* gate runs only: the job's tokens on stdout */
            printf("LLMJOB %s job=%llu utt=%d kind=%d tokens", m->name, (unsigned long long)L->jobs, L->utt, kind);
            for (int i = 0; i < L->ncalls; i++) printf(" %d", L->gen[i]);
            printf("\n");
        }
        L->jobs++;
    }
}
/* the prefix: ceil(P / T) calls of the groups from position 0 (mb-interp llm's prefix loop; no head), on copy `kind` */
static void llm_prefill(mm_model *m, int kind)
{
    mm_llm *L = m->llm;
    const int64_t t0 = mm_now();
    for (int g = 0; g < L->ng; g++) memset(llm_gin(&m->g[g][kind], 1), 0, tb(&m->g[g][kind], m->g[g][kind].inputs[1]));
    const int *pids = L->pr + 1;
    for (int i = 0; i < L->P; i += L->T) {
        L->n = L->P - i < L->T ? L->P - i : L->T;
        L->pos = i;
        llm_host(m, pids + i, L->n, i);
        for (int g = 0; g < L->ng; g++) llm_group(m, kind, g);
    }
    uint32_t h = 2166136261u;                       /* FNV-1a of the prefix cache (identity of the prefill across builds) */
    for (int g = 0; g < L->ng; g++) {
        const uint8_t *p = (const uint8_t *)llm_gin(&m->g[g][kind], 1);
        for (size_t k = 0, nb = tb(&m->g[g][kind], m->g[g][kind].inputs[1]); k < nb; k++) h = (h ^ p[k]) * 16777619u;
    }
    L->kvready = 1;
    printf("LLMPREFIX %s P=%d calls=%d kind=%d ms=%.1f kvhash=%08x\n", m->name, L->P, (L->P + L->T - 1) / L->T, kind,
           (mm_now() - t0) / 1e6, h);
}
static void load_llm(mm_model *m, const char *line)
{
    char dir[512], prm[512], emb[512], stp[512], ty[16];
    int nc = 6, hd = 128, kvh = 2, wm = 0;
    mm_llm *L = m->llm = calloc(1, sizeof *L);
    if (sscanf(line, "model %31s %15s %d %d %511s %511s %511s %511s %511s %d %d %d %d", m->name, ty, &m->attn, &m->rowq, dir, prm, emb,
               stp, L->kvp, &nc, &hd, &kvh, &wm) < 9 || nc < 1 || hd < 2 || kvh < 1) { fprintf(stderr, "k3mm: bad llm line: %s\n", line); exit(2); }
    L->wmap = wm == 1;
#ifndef XW_INTERP_OLD_MB
    if (L->wmap) { fprintf(stderr, "k3mm: llm %s: WMAP needs the k3ir-layout plan interpreter\n", m->name); exit(2); }
#endif
    char a[600], b[600], c[600];
    for (L->ng = 0; L->ng < MM_G - 1; L->ng++) {
        snprintf(a, sizeof a, "%s/g%d.plan", dir, L->ng);
        FILE *f = fopen(a, "rb");
        if (!f) break;
        fclose(f);
        snprintf(b, sizeof b, "%s/g%d.wblob", dir, L->ng); snprintf(c, sizeof c, "%s/g%d.cblob", dir, L->ng);
        mbpi_load_graph(&m->g[L->ng][0], a, b, c);
#ifdef XW_INTERP_OLD_MB
        if (L->wmap && xw_wmap_graph(&m->g[L->ng][0], b)) exit(2);
#endif
    }
    if (!L->ng) { fprintf(stderr, "k3mm: llm %s: no %s/g0.plan\n", m->name, dir); exit(2); }
    snprintf(a, sizeof a, "%s/head.plan", dir); snprintf(b, sizeof b, "%s/head.wblob", dir); snprintf(c, sizeof c, "%s/head.cblob", dir);
    mbpi_load_graph(&m->g[L->ng][0], a, b, c);
#ifdef XW_INTERP_OLD_MB
    if (L->wmap && xw_wmap_graph(&m->g[L->ng][0], b)) exit(2);
#endif
    m->ng = L->ng + 1;
    mbpi_graph *G0 = &m->g[0][0];
    L->half = hd / 2;
    L->T = (int)(tb(G0, G0->inputs[2]) / 4 / L->half);
    L->d = (int)(tb(G0, G0->inputs[0]) / 4 / L->T);
    L->kvd = kvh * hd;
    L->N = (int)(tb(G0, G0->outputs[1]) / 4 / ((size_t)L->T * L->kvd) / 2);
    L->S = (int)(tb(G0, G0->inputs[4]) / 4 / L->T) - L->T;
    for (int g = 0; g < L->ng; g++) {
        mbpi_graph *G = &m->g[g][0];
        if (G->n_in != 5 || G->n_out != 2 || tb(G, G->inputs[1]) != (size_t)2 * L->N * L->S * L->kvd * 4) {
            fprintf(stderr, "k3mm: llm %s: group %d interface does not match (x, kv, cos, sin, bias -> x', kv_new)\n", m->name, g); exit(2);
        }
    }
    mbpi_graph *H = &m->g[L->ng][0];
    for (int i = 0; i < H->n_out; i++) L->V += (int)(tb(H, H->outputs[i]) / 4);
    int64_t nb;
    L->pr = mbpi_read_file(prm, &nb);
    if (!L->pr) { fprintf(stderr, "k3mm: llm %s: cannot read %s\n", m->name, prm); exit(2); }
    {                                               /* EMB16 mapped read-only (272 MB for Qwen2.5-0.5B; only touched rows page in) */
        const int fd = open(emb, O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st) || st.st_size != (off_t)L->V * L->d * 2) {
            fprintf(stderr, "k3mm: llm %s: emb %s: %lld bytes, want V %d x d %d x 2\n", m->name, emb, fd < 0 ? -1LL : (long long)st.st_size, L->V, L->d); exit(2);
        }
        L->emb = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (L->emb == MAP_FAILED) { perror("k3mm: llm emb mmap"); exit(2); }
    }
    (void)stp;
    L->P = L->pr[0];
    const int *u = L->pr + 1 + L->P, *uend = (const int *)((const char *)L->pr + nb);
    L->ustart = calloc(8192, sizeof(int *));
    while (u < uend && L->nutt < 8192) {
        if (u[0] < 1 || u[0] > L->T) { fprintf(stderr, "k3mm: llm %s: utterance of %d tokens (T %d)\n", m->name, u[0], L->T); exit(2); }
        L->ustart[L->nutt++] = u; u += 1 + u[0];
    }
    if (!L->nutt) { fprintf(stderr, "k3mm: llm %s: no utterances\n", m->name); exit(2); }
    if (strcmp(L->kvp, "-")) {
        for (int g = 0; g < L->ng; g++) {           /* the prefix cache (mb-interp llm --kv-out) */
            int64_t kb;
            snprintf(a, sizeof a, "%s.g%d.bin", L->kvp, g);
            float *kv = mbpi_read_file(a, &kb);
            if (!kv || kb != (int64_t)tb(&m->g[g][0], m->g[g][0].inputs[1])) { fprintf(stderr, "k3mm: llm %s: bad %s\n", m->name, a); exit(2); }
            memcpy(llm_gin(&m->g[g][0], 1), kv, (size_t)kb);
            free(kv);
        }
        L->kvready = 1;
    }
    L->ncalls = nc;
    L->cos = malloc((size_t)L->T * L->half * 4); L->sin = malloc((size_t)L->T * L->half * 4);
    L->bias = malloc((size_t)L->T * (L->S + L->T) * 4); L->logits = malloc((size_t)L->V * 4);
    L->gen = calloc((size_t)nc, 4);
    m->type = MT_LLM; m->qkind = 0;
    for (int c2 = 0; c2 < nc; c2++)
        for (int g = 0; g <= L->ng; g++) add_unit(m, U_LLM, g, c2 * (L->ng + 1) + g, 0);
    printf("LLMMODEL %s groups=%d T=%d S=%d N=%d d=%d kvd=%d V=%d P=%d utterances=%d calls=%d units=%d kv=%s\n", m->name, L->ng, L->T,
           L->S, L->N, L->d, L->kvd, L->V, L->P, L->nutt, nc, m->nu, L->kvp);
    if (L->wmap) printf("LLMWMAP %s graphs=%d mapped\n", m->name, m->ng);
}
#endif
#ifdef XK_SU
#include "su.h"   /* suite-ports: libsuite_units (gmpc k1gen, emap K1, imu_ekf, vio_fe, map_backend): `model NAME su SPEC` */
typedef struct { void (*body)(void *, int, int); void *arg; } su_job;
static void su_range(void *ctx, int64_t i0, int64_t i1, int wid) { (void)wid; su_job *j = ctx; j->body(j->arg, (int)i0, (int)i1); }
static void su_par_xw(void *pctx, int n, void (*body)(void *, int, int), void *arg)
{
    (void)pctx;
    xw_team *T = mbpi_cur_team;
    xw_breath();
    if (!T || xw_team_size(T) < 2 || n < 2) { body(arg, 0, n); return; }
    su_job j = {body, arg};
    xw_team_parallel(T, n, 1, su_range, &j);
}
static void su_breath_xw(void) { xw_breath(); }
static void run_su(mm_model *m, int u)
{
    xw_team *T = mbpi_cur_team;
    su_set_par(su_par_xw, NULL, T ? xw_team_size(T) : 1);
    if (su_run(m->su, u)) { fprintf(stderr, "k3mm: %s su unit %d failed\n", m->name, u); _exit(5); }
    m->nexec++;
}
#endif
static void run_vq_unit(mm_model *m, int type, int kind, int arg)
{
    if (type == U_GMPC) run_gmpc(m);
    else if (type == U_EMAP) run_emap(m);
    else if (type == U_VAD) run_vad(m);
    else if (type == U_ASR) run_asr(m, kind, arg);
    else run_warm(m, kind);
}
static void dump_vq_integ(mm_model *m, FILE *f, const char *prefix)
{
    if (!m->nexec) return;              /* never ran: no output state (emap / speech buffers do not exist yet) */
    if (m->type == MT_GMPC) {           /* NAME.out: nodes (hnode+1) x 12 | u0 12; NAME.in: the plan's gmpc_bench --in file */
#ifdef XK_GMPC
        fwrite(m->gmnodes, 4, (size_t)m->steps * 12, f); fwrite(m->gmu0, 4, 12, f);
        char p[600];
        if (m->ihreq) {                 /* ih form: NAME.all = the first min(jobs, requests) outputs, in request order */
            snprintf(p, sizeof p, "%s.%s.all", prefix, m->name);
            FILE *g = fopen(p, "wb");
            const uint64_t nj = m->nexec < (uint64_t)m->ihn ? m->nexec : (uint64_t)m->ihn;
            if (g) { fwrite(m->ihall, 4, (size_t)nj * (m->steps * 12 + 12), g); fclose(g); }
            return;
        }
        snprintf(p, sizeof p, "%s.%s.in", prefix, m->name);
        FILE *g = fopen(p, "wb");
        if (g) {
            const gmpc_input *in = m->gmin;
            float t[6] = {in->cx, in->cy, in->vx, in->wz, in->heading, in->t0};
            fwrite(in->state, 4, 37, g); fwrite(m->gmnodes0, 4, (size_t)m->steps * 12, g); fwrite(t, 4, 6, g);
            fwrite(&m->gmseed, 4, 1, g); fwrite(m->gmpatch, 4, m->n * m->n, g);
            fclose(g);
        }
#endif
    } else if (m->type == MT_EMAP) {    /* emap_bench --dump record of the last update */
#ifdef XK_EMAP
        const size_t nn = (size_t)m->emn * m->emn;
        float *hs = malloc(4 * nn), *vs = malloc(4 * nn);
        emap_state(m->em, hs, vs);
        int hd[2] = {m->steps, m->emnpts};
        double cc[2] = {m->emcx, m->emcy};
        fwrite(hd, 4, 2, f); fwrite(cc, 8, 2, f);
        fwrite(hs, 4, nn, f); fwrite(vs, 4, nn, f);
        fwrite(m->x, 4, nn, f); fwrite(m->qx, 4, nn, f); fwrite(m->xv, 4, nn, f);
        free(hs); free(vs);
#endif
    } else if (m->type == MT_VAD) {     /* probabilities of the stream's first pass (speech_bench vad --dump) */
#ifdef XK_SPEECH
        const int n = xs_vad_nchunks(m->sp), k = m->nexec < (uint64_t)n ? (int)m->nexec : n;
        fwrite(xs_vad_probs(m->sp), 4, (size_t)k, f);
#endif
    } else if (m->type == MT_ASR) {     /* text of the last run (speech_bench asr --dump) */
#ifdef XK_SPEECH
        fputs(xs_asr_text(m->sp), f);
#endif
    }
    (void)prefix;
}
static void run_units(mm_model *m, int kind, int u0, int u1)
{
    if (m->type == MT_HRUN || m->type == MT_GRUN || m->type == MT_HDDPM || m->type == MT_HCHUNK || m->type == MT_GDDPM) {   /* contiguous op units -> one device range */
        for (int u = u0; u < u1;) {
            const uint64_t t0 = g_optime ? mbpi_now_ns() : 0;
            int v = u + 1;
            if (m->u[u].type == U_XOP) {
                while (v < u1 && m->u[v].type == U_XOP && m->u[v].graph == m->u[v - 1].graph && m->u[v].op == m->u[v - 1].op + 1) v++;
                run_xops(m, m->u[u].graph, m->u[u].op, m->u[v - 1].op + 1);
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
            
#ifdef XK_SU
            else if (x->type == U_SU) run_su(m, x->op);
#endif
#ifdef XK_LLM
            else if (x->type == U_LLM) run_llm(m, kind, x->op);
#endif
            else if (x->type >= U_GMPC) run_vq_unit(m, x->type, kind, x->arg);
            else if (x->type == U_SYNTH) run_synth(m, u);
            else run_glue(m, x->arg, x->op);
            m->optime[m->qkind ? (kind & 1) : kind][u] += mbpi_now_ns() - t0;
            m->opcount[m->qkind ? (kind & 1) : kind][u]++;
            continue;
        }
        if (x->type == U_OP) mbpi_run_ops(&m->g[x->graph][kind], x->op, x->op + 1);
        else if (x->type == U_QNN) run_qnn(m, x->graph);
        else if (x->type == U_ORT) run_ort(m);
        
#ifdef XK_SU
            else if (x->type == U_SU) run_su(m, x->op);
#endif
#ifdef XK_LLM
            else if (x->type == U_LLM) run_llm(m, kind, x->op);
#endif
            else if (x->type >= U_GMPC) run_vq_unit(m, x->type, kind, x->arg);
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
#ifdef XK_HTP
/* lane sharing with QNN contexts (REPORT 14.1 / 16: --share = init bit 8, VTCM + HMX acquired per range) when the models
 * file also loads a QNN HTP context (g_htp_share) */
static int g_htp_inited;
extern int htp_f16hmx __attribute__((weak));     /* harness_hexagon htp_kern.c: cached HTP_F16HMX (-1 = read env) */
/* harness_hexagon htp_cut.c (vq-fd-kernels): reason bits of an op boundary that is unsafe when other graphs run between
 * the two ranges (1 CPU neighbour, 4 dav4 VTCM arena, 8 q8 VTCM arena live, 16 cnn VTCM-resident plan). Read right after
 * the graph's htp_prepare: the q8 arena plan is per process and the next q8 graph replaces it. */
extern int htp_cut_unsafe(htp_graph *G, int i) __attribute__((weak));
static uint8_t *htp_cut_map(htp_graph *G, const char *name)
{
    uint8_t *u = calloc((size_t)G->g.n_ops + 1, 1);
    if (!htp_cut_unsafe) { printf("HTPCUT %s no cut map in this htp build: every op boundary taken as safe\n", name); return u; }
    int ns = 0, why = 0;
    for (int i = 1; i < G->g.n_ops; i++) {
        const int r = htp_cut_unsafe(G, i) & ~2;
        u[i] = r != 0;
        ns += !r;
        why |= r;
    }
    printf("HTPCUT %s safe_cuts=%d/%d reasons=0x%x\n", name, ns, G->g.n_ops - 1, why);
    return u;
}
/* the init mode of harness_hexagon's own `htp` binary (htp_main.c, the htp-qnn252 paired-session default): with the fp16
 * HMX variant (HTP_F16HMX=1 in the environment when the first htp model loads) worker spin (bit 9), the cross-op weight
 * prefetch thread (bit 11) and executor spin (bit 12); with the wake scheme (default; HTP_WAKE=0 opts out) fast stamps
 * (bit 10) and mailbox dispatch (bit 13); each overridable by its env flag (HTP_SPIN / HTP_NOSPIN, HTP_FASTTS, HTP_WPF,
 * HTP_EXECSPIN, HTP_MBOX); executor polling (bit 14) and the wake scheme (bit 15) are set by htp_init itself */
static int hm_f16(const char *n) { if (getenv(n)) return atoi(getenv(n)) != 0; return getenv("HTP_F16HMX") && atoi(getenv("HTP_F16HMX")); }
static int hm_wake(const char *n)
{
    if (getenv(n)) return atoi(getenv(n)) != 0;
    if (!(getenv("HTP_WAKE") && !atoi(getenv("HTP_WAKE")))) return 1;
    return hm_f16(n);
}
static int hm_spin(void)
{
    if (getenv("HTP_NOSPIN") && atoi(getenv("HTP_NOSPIN"))) return 0;
    if (getenv("HTP_SPIN")) return atoi(getenv("HTP_SPIN")) != 0;
    return getenv("HTP_F16HMX") && atoi(getenv("HTP_F16HMX"));
}
static void htp_init_once(void)
{
    if (g_htp_inited) return;
    const int mode = atoi(getenv("XK_HTP_POWER") ? getenv("XK_HTP_POWER") : "1") | (g_htp_share ? 0x100 : 0) |
                     (hm_spin() ? 0x200 : 0) | (hm_wake("HTP_FASTTS") ? 0x400 : 0) | (hm_f16("HTP_WPF") ? 0x800 : 0) |
                     (hm_f16("HTP_EXECSPIN") ? 0x1000 : 0) | (hm_wake("HTP_MBOX") ? 0x2000 : 0);
    printf("HTPINIT mode=0x%x\n", mode);
    htp_init(mode);
    g_htp_inited = 1;
}
/* Q351 early wakeup before a time-triggered release on an H lane (--htp-ewake 1, the default): htp_wait_release(gate)
 * sends the DSP its wakeup packet HTP_EWAKE_US (1000) before the gate and returns at the gate (usleep; the walkers run
 * SCHED_FIFO, so with no timer slack); the job is issued right after, as in the htp runtime's own periodic loops.
 * Counted: releases with a packet (enough lead) and without (the walker reached the entry less than HTP_EWAKE_US
 * before its gate: the DSP is still polling after the previous range then, or asleep and pays the re-wake). */
static int g_htp_ewake = 1;
static long g_ewake_sent, g_ewake_late;
static void ex_release_wait(void *c, int model, int kind, int64_t gate_ns)
{
    (void)c;
#ifdef XK_GMPC
    /* vq-concurrent: GMPC_PREWARM_MS > 0: a tiny plan on the model's warm handle that long before a gated GPU release */
    if (kind == KIND_GPU && g_models[model].type == MT_GMPC && g_models[model].gmw) {
        static double lead = -1;
        if (lead < 0) lead = atof(getenv("GMPC_PREWARM_MS") ? getenv("GMPC_PREWARM_MS") : "0");
        const int64_t t = gate_ns - (int64_t)(lead * 1e6);
        if (mm_now() < t) {
            struct timespec ts = {(time_t)(t / 1000000000), (long)(t % 1000000000)};
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
            gmpc_one(&g_models[model], g_models[model].gmw, NULL, NULL);
        }
        return;
    }
#endif
    if (!g_htp_ewake || kind != KIND_HTP || !g_htp_inited) return;
    const mm_model *m = &g_models[model];
    if (m->type != MT_HRUN && m->type != MT_HDDPM && m->type != MT_HCHUNK) return;
    static int ew = -2;
    if (ew == -2) ew = getenv("HTP_EWAKE_US") ? atoi(getenv("HTP_EWAKE_US")) : 1000;
    if (ew <= 0) return;
    const double t_ms = gate_ns / 1e6;
    if (htp_now_ms() < t_ms - ew / 1000.0) g_ewake_sent++;
    else g_ewake_late++;
    htp_wait_release(t_ms);
}
#endif
static int dcmp(const void *x, const void *y) { const double u = *(const double *)x, v = *(const double *)y; return u < v ? -1 : u > v; }
static void load_model(const char *line)
{
    mm_model *m = &g_models[g_nmodels];
    m->wlink = -1;
    char ty[16], a[6][512];
    int steps = 5;
    memset(a, 0, sizeof a);
    int n = sscanf(line, "model %31s %15s %d %d %511s %511s %511s %511s %511s %511s %d", m->name, ty, &m->attn,
                   &m->rowq, a[0], a[1], a[2], a[3], a[4], a[5], &steps);
    if (n < 6 && !(n >= 2 && (ty[0] == 'q' || !strcmp(ty, "hrun") || !strcmp(ty, "grun") || !strcmp(ty, "hddpm") || !strcmp(ty, "hchunk") || !strcmp(ty, "su") || !strcmp(ty, "cg") || !strcmp(ty, "codegen") || !strcmp(ty, "gmpc") || !strcmp(ty, "gddpm") || !strcmp(ty, "emap") || !strcmp(ty, "vad") || !strcmp(ty, "asr") || !strcmp(ty, "asrn") || !strcmp(ty, "wenc") || !strcmp(ty, "warm") ||
                              !strcmp(ty, "ort")))) { fprintf(stderr, "k3mm: bad model line: %s\n", line); exit(2); }
    int64_t sz;
    if (!strcmp(ty, "run")) {
        m->type = MT_RUN;
        m->ng = 1;
        load_prefix(&m->g[0][0], a[0]);
        m->in = mbpi_read_file(a[1], &sz);
        m->insz = sz;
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
    } else if (!strcmp(ty, "hddpm")) {
#ifdef XK_HTP
        /* model NAME hddpm PLAN_PREFIX WIN.bin SCHED.bin TEMB.bin [STEPS]: re-scan (no ATTN / ROWQ fields) */
        char pp[3][560];
        memset(a, 0, sizeof a);
        if (sscanf(line, "model %31s %15s %511s %511s %511s %511s", m->name, ty, a[0], a[1], a[2], a[3]) != 6) {
            fprintf(stderr, "k3mm: bad hddpm line: %s\n", line); exit(2);
        }
        snprintf(pp[0], sizeof pp[0], "%s.plan", a[0]); snprintf(pp[1], sizeof pp[1], "%s.wblob", a[0]);
        snprintf(pp[2], sizeof pp[2], "%s.cblob", a[0]);
        htp_init_once();
        htp_graph *G = htp_load(pp[0], pp[1], pp[2], m->name);
        htp_prepare(G);
        m->xunsafe = htp_cut_map(G, m->name);
        mbpi_graph *g = &G->g;
        if (g->n_in != 3 || g->n_out < 1) { fprintf(stderr, "k3mm: hddpm %s: plan needs inputs x, temb, cond\n", m->name); exit(2); }
        for (int i = 0; i < 3; i++)
            if (g->t[g->inputs[i]].dtype != DT_F32) { fprintf(stderr, "k3mm: hddpm %s: inputs must be f32\n", m->name); exit(2); }
        int64_t sb, tbz;
        m->win = mbpi_read_file(a[1], &sz);
        m->sch = mbpi_read_file(a[2], &sb);
        m->temb = mbpi_read_file(a[3], &tbz);
        m->steps = (int)(sb / (6 * 8));
        m->n = (size_t)g->t[g->inputs[0]].nelem;
        m->ne = (size_t)g->t[g->inputs[1]].nelem;
        m->nc = (size_t)g->t[g->inputs[2]].nelem;
        if ((size_t)sz < (m->nc + m->n + (size_t)m->steps * m->n) * 4) { fprintf(stderr, "k3mm: hddpm %s: short window file\n", m->name); exit(2); }
        m->x = malloc(m->n * 4);
        m->xg = G; m->type = MT_HDDPM; m->qkind = KIND_HTP; m->ng = 0;
        m->xn_in = 0; m->xn_out = 0;
        add_unit(m, U_GLUE, 0, 0, GL_DD_INIT);
        for (int st = 0; st < m->steps; st++) {
            add_unit(m, U_GLUE, 0, st, GL_DD_PRE);
            for (int i = 0; i < g->n_ops; i++) add_unit(m, U_XOP, 0, i, 0);
            add_unit(m, U_GLUE, 0, st, GL_DD_POST);
        }
        printf("HTPMODEL %s hddpm ops=%d steps=%d units=%d cpu_fallback_ops=%d\n", m->name, g->n_ops, m->steps, m->nu, G->nfallback);
#else
        fprintf(stderr, "k3mm: hddpm model %s needs -DXK_HTP\n", m->name); exit(2);
#endif
    } else if (!strcmp(ty, "hchunk")) {
#ifdef XK_HTP
        /* model NAME hchunk V_PREFIX P_PREFIX S_PREFIX OBS.bin TEMB.bin [STEPS] (vq-concurrent): re-scan */
        int st = 5;
        memset(a, 0, sizeof a);
        if (sscanf(line, "model %31s %15s %511s %511s %511s %511s %511s %d", m->name, ty, a[0], a[1], a[2], a[3], a[4], &st) < 7) {
            fprintf(stderr, "k3mm: bad hchunk line: %s\n", line); exit(2);
        }
        static const char *gn[3] = {"vision", "prefix", "step"};
        htp_init_once();
        for (int k = 0; k < 3; k++) {
            char pp[3][560], nm[64];
            snprintf(pp[0], sizeof pp[0], "%s.plan", a[k]); snprintf(pp[1], sizeof pp[1], "%s.wblob", a[k]);
            snprintf(pp[2], sizeof pp[2], "%s.cblob", a[k]);
            snprintf(nm, sizeof nm, "%.31s.%s", m->name, gn[k]);
            htp_graph *G = htp_load(pp[0], pp[1], pp[2], nm);
            htp_prepare(G);
            m->xun3[k] = htp_cut_map(G, nm);
            m->xgs[k] = G;
        }
        htp_graph *V = m->xgs[0], *P = m->xgs[1], *S = m->xgs[2];
        m->steps = st;
        m->pix = htp_tbytes(V, V->g.inputs[0]); m->lang = htp_tbytes(P, P->g.inputs[1]);
        m->state = htp_tbytes(P, P->g.inputs[2]); m->noise = htp_tbytes(S, S->g.inputs[1]);
        const size_t rec = m->pix + m->lang + m->state + m->noise, tsz = htp_tbytes(S, S->g.inputs[2]);
        int64_t tbz;
        m->in = mbpi_read_file(a[3], &sz);
        m->temb = mbpi_read_file(a[4], &tbz);
        if ((size_t)sz < rec || sz % (int64_t)rec || tbz != (int64_t)(st * tsz)) { fprintf(stderr, "k3mm: hchunk %s: obs / temb sizes\n", m->name); exit(2); }
        if (htp_tbytes(V, V->g.outputs[0]) != htp_tbytes(P, P->g.inputs[0]) || htp_tbytes(P, P->g.outputs[0]) != htp_tbytes(S, S->g.inputs[0])) {
            fprintf(stderr, "k3mm: hchunk %s: graph interfaces do not match\n", m->name); exit(2);
        }
        m->x = malloc(m->noise); m->xv = malloc(m->noise);
        m->type = MT_HCHUNK; m->qkind = KIND_HTP; m->ng = 0; m->xn_in = 0; m->xn_out = 0;
        add_unit(m, U_GLUE, 0, 0, GL_CH_VIN);
        for (int i = 0; i < V->g.n_ops; i++) add_unit(m, U_XOP, 0, i, 0);
        add_unit(m, U_GLUE, 1, 0, GL_CH_PIN);
        for (int i = 0; i < P->g.n_ops; i++) add_unit(m, U_XOP, 1, i, 0);
        add_unit(m, U_GLUE, 2, 0, GL_CH_SINIT);
        for (int s2 = 0; s2 < st; s2++) {
            add_unit(m, U_GLUE, 2, s2, GL_CH_SPRE);
            for (int i = 0; i < S->g.n_ops; i++) add_unit(m, U_XOP, 2, i, 0);
            add_unit(m, U_GLUE, 2, s2, GL_CH_SPOST);
        }
        printf("HTPMODEL %s hchunk ops=%d/%d/%d steps=%d units=%d cpu_fallback_ops=%d\n", m->name, V->g.n_ops, P->g.n_ops,
               S->g.n_ops, st, m->nu, V->nfallback + P->nfallback + S->nfallback);
#else
        fprintf(stderr, "k3mm: hchunk model %s needs -DXK_HTP\n", m->name); exit(2);
#endif
    } else if (!strcmp(ty, "gmpc")) {
#ifdef XK_GMPC
        /* model NAME@K gmpc N H ND [NSUB] [ROUGH 0|1] [JLIM 0|1] [HNODE] (vq-concurrent), or (vq-integ)
         * model NAME@K gmpc MODE [ROUGH 0|1] [JLIM 0|1] with MODE a named configuration (gmpc_modes below: the loco-hybrid
         * v2 mode table m1 / m2 / m3 and the vq-gpu-mpc operating points light / middle / heavy).
         * One full-order Go1 sampling-MPC plan per job (runtime/gpu_mpc; the gmpc_bench input: standing Go1, vx 0.5, flat or
         * rough patch). Backend by kind: NAME@G = the GPU (OpenCL), any CPU kind = the NEON backend with the sample groups
         * of each annealing iteration split over the entry's team (byte-identical to the standalone CPU backend).
         * GMPC_PREWARM_MS > 0 at load (GPU): a warm handle (N 32, H 8, 1 iteration) run that long before each gated release */
        static const struct { const char *name; int N, H, nd, ns, hn; } gmpc_modes[] = {
            {"m1", 256, 25, 1, 2, 5}, {"m2", 512, 25, 2, 2, 5}, {"m3", 1024, 25, 4, 2, 5},
            {"light", 512, 16, 2, 2, 4}, {"middle", 1024, 16, 2, 2, 4}, {"heavy", 2048, 25, 4, 2, 5}, {"m3v3", 512, 25, 4, 2, 5}, {"v4m1", 128, 25, 1, 2, 5}, {"v4m2", 256, 25, 2, 2, 5}, {"v4m3", 256, 25, 4, 2, 5}};
        int N = 512, Hh = 16, nd = 2, ns = -1, rough = 0, jl = 1, hn = 4, sng = -1;
        char mode[32] = "";
        char ihopen[512], ihreqs[512];
        if (sscanf(line, "model %31s %15s ih %511s %511s", m->name, ty, ihopen, ihreqs) == 4) {
            /* k3-rocky: model NAME@K gmpc ih OPEN.bin REQS.bin: the loco-hybrid runner's planner (runtime/gpu_mpc_ih,
             * Dima's isaac tree): OPEN.bin = py_open2's arguments (i32 N H hnode nd nsub map_n threads, f32 f[16]; threads
             * ignored: the walker team runs the sample groups), REQS.bin = py_plan requests (gm_ih_plan), one per job in
             * order, wrapping past the first. CPU kinds only. */
            int64_t ob, rb;
            char *op = mbpi_read_file(ihopen, &ob);
            int32_t a7[7];
            float f[16];
            if (!op || ob != 7 * 4 + 16 * 4) { fprintf(stderr, "k3mm: gmpc ih %s: bad %s\n", m->name, ihopen); exit(2); }
            memcpy(a7, op, sizeof a7); memcpy(f, op + sizeof a7, sizeof f);
            gmpc_cfg c;
            gmpc_default_cfg(&c, GMPC_FULL);
            c.backend = GMPC_CPU; c.nsample = a7[0]; c.horizon = a7[1]; c.hnode = a7[2]; c.ndiffuse = a7[3]; c.nsub = a7[4];
            c.cpu_threads = 1;
            c.dt = f[0]; c.temp = f[1]; c.horizon_diffuse_factor = f[2]; c.traj_diffuse_factor = f[3]; c.sigma_scale = f[4];
            c.map_n = a7[5]; c.map_res = f[5];
            c.params[GP_AMP] = f[6]; c.params[GP_HBODY] = f[7]; c.params[63] = f[8]; c.params[GP_JLIM] = f[9];  /* 63: GP_COSTV1 */
            c.params[GP_JLO0] = f[10]; c.params[GP_JHI0] = f[11]; c.params[GP_JLO1] = f[12]; c.params[GP_JHI1] = f[13];
            c.params[GP_JLO2] = f[14]; c.params[GP_JHI2] = f[15];
            const char *at = strrchr(m->name, '@');
            if (at && (at[1] == 'G' || at[1] == 'S')) { fprintf(stderr, "k3mm: gmpc ih %s: CPU kinds only\n", m->name); exit(2); }
            m->gmcpu = 1;
            const int64_t to = mm_now();
            m->gm = gmpc_open(&c);
            if (!m->gm) { fprintf(stderr, "k3mm: gmpc ih %s: open failed\n", m->name); exit(2); }
            m->steps = a7[2] + 1;
            m->ihP = a7[5] * a7[5];
            m->ihrec = 4u * (size_t)(37 + m->ihP + 8 + m->steps * 12);
            m->ihreq = mbpi_read_file(ihreqs, &rb);
            if (!m->ihreq || rb <= 0 || rb % (int64_t)m->ihrec) {
                fprintf(stderr, "k3mm: gmpc ih %s: %s is not a whole number of %zu-byte requests\n", m->name, ihreqs, m->ihrec); exit(2);
            }
            m->ihn = (int)(rb / (int64_t)m->ihrec);
            m->gmnodes = calloc((size_t)m->steps * 12, 4); m->gmnodes0 = calloc((size_t)m->steps * 12, 4); m->gmu0 = calloc(12, 4);
            m->ihall = calloc((size_t)m->ihn * (m->steps * 12 + 12), 4);
            m->gmdev = calloc(200000, 8); m->gmpre = calloc(200000, 8);
            m->n = (size_t)a7[5];
            m->type = MT_GMPC; m->qkind = 0; m->ng = 0;
            add_unit(m, U_GMPC, 0, 0, 0);
            printf("GMPCMODEL %s mode=ih backend=cpu N=%d H=%d nd=%d nsub=%d hnode=%d map_n=%d requests=%d open_ms=%.1f\n", m->name,
                   a7[0], a7[1], a7[3], a7[4], a7[2], a7[5], m->ihn, (double)(mm_now() - to) / 1e6);
            goto gm_loaded;
        }
        if (sscanf(line, "model %31s %15s %31s", m->name, ty, mode) == 3 && mode[0] >= 'a' && mode[0] <= 'z') {
            int k = 0, nk = (int)(sizeof gmpc_modes / sizeof gmpc_modes[0]);
            while (k < nk && strcmp(gmpc_modes[k].name, mode)) k++;
            if (k == nk) { fprintf(stderr, "k3mm: gmpc %s: unknown mode %s\n", m->name, mode); exit(2); }
            N = gmpc_modes[k].N; Hh = gmpc_modes[k].H; nd = gmpc_modes[k].nd; ns = gmpc_modes[k].ns; hn = gmpc_modes[k].hn;
            sscanf(line, "model %*s %*s %*s %d %d %d", &rough, &jl, &sng);
        } else if (sscanf(line, "model %31s %15s %d %d %d %d %d %d %d", m->name, ty, &N, &Hh, &nd, &ns, &rough, &jl, &hn) < 5 || hn < 1 || hn > GMPC_MAXHN) {
            fprintf(stderr, "k3mm: bad gmpc line: %s\n", line); exit(2);
        }
        const char *at = strrchr(m->name, '@');
        m->gmcpu = !(at && at[1] == 'G');
        /* vq-integ2: NAME@S = the CPU+GPU split (backend GMPC_SPLIT, Q541): placed on a CPU team entry (the solver's
         * GPU + A78C x4 device), its sample range [ng, N] over the entry's team, [0, ng) on the GPU with the launch / flag
         * poll on a proxy thread pinned to GMPC_SPLIT_PROXY (default CPU 6, an A55; SCHED_OTHER: a FIFO proxy spinning on
         * the flag stalled the first N512 plan by 0.9-1.8 s = until RT throttling, GMPC_SPLIT_PROXY_FIFO=prio opts in; "off" =
         * inline on the team master, an A78C, as the standalone bench without a proxy).
         * ng fixed per mode for reproducible plans: the mode form's 3rd number, else GMPC_SPLIT_NG, else by N
         * (N128 64, N256 128, N512 272, N1024 544: the best fixed shares of the C730 sweep, near 64-sample GPU rounds).
         * GMPC_SPLIT_PREWAKE_MS (default 3; 0 = off): in table runs the team is opened and spins that long before each
         * gated release (xw_exec.team_prewake_ns). */
        m->gmsplit = at && at[1] == 'S';
        gmpc_cfg c;
        gmpc_default_cfg(&c, GMPC_FULL);
        c.backend = m->gmsplit ? GMPC_SPLIT : (m->gmcpu ? GMPC_CPU : GMPC_GPU); c.nsample = N; c.horizon = Hh; c.hnode = hn; c.ndiffuse = nd; c.wait_mode = 3;
        c.cpu_threads = 1;          /* CPU: no own workers; the walker team runs the sample groups (gmpc_cpu_set_par) */
        if (ns > 0) c.nsub = ns;
        c.params[GP_JLIM] = (float)jl;
        if (getenv("GMPC_P")) {        /* vq-integ: parameter overrides "IDX=VALUE,..." (GP_* indices), e.g. the controller's gait */
            for (const char *q = getenv("GMPC_P"); *q;) {
                const int ix = atoi(q);
                const char *e = strchr(q, '=');
                if (!e || ix < 0 || ix >= GMPC_NP) { fprintf(stderr, "k3mm: bad GMPC_P %s\n", getenv("GMPC_P")); exit(2); }
                c.params[ix] = (float)atof(e + 1);
                q = strchr(e, ',');
                if (!q) break;
                q++;
            }
            printf("GMPCPARAMS %s %s\n", m->name, getenv("GMPC_P"));
        }
        char *env_ng = getenv("GMPC_SPLIT_NG") ? strdup(getenv("GMPC_SPLIT_NG")) : NULL;
        char *env_px = getenv("GMPC_SPLIT_PROXY") ? strdup(getenv("GMPC_SPLIT_PROXY")) : NULL;
        if (m->gmsplit) {           /* the split backend reads its options at open */
            char v[32];
            const int ng = sng >= 0 ? sng : env_ng ? atoi(env_ng) : N <= 128 ? 64 : N <= 256 ? 128 : N <= 512 ? 272 : 544;
            snprintf(v, sizeof v, "%d", ng); setenv("GMPC_SPLIT_NG", v, 1);
            if (!env_px) setenv("GMPC_SPLIT_PROXY", "6", 1);
            else if (!strcmp(env_px, "off")) unsetenv("GMPC_SPLIT_PROXY");   /* inline: the team master launches / polls */
        }
        const int64_t to = mm_now();
        m->gm = gmpc_open(&c);
        if (!m->gm) { fprintf(stderr, "k3mm: gmpc %s: open failed\n", m->name); exit(2); }
        const double open_ms = (double)(mm_now() - to) / 1e6;
        if (m->gmsplit) {           /* restore the caller's environment */
            if (env_ng) setenv("GMPC_SPLIT_NG", env_ng, 1); else unsetenv("GMPC_SPLIT_NG");
            if (!env_px) unsetenv("GMPC_SPLIT_PROXY");
            else setenv("GMPC_SPLIT_PROXY", env_px, 1);
        }
        const int px_env = env_px != NULL;
        free(env_ng); free(env_px);
        if (!m->gmcpu && getenv("GMPC_PREWARM_MS") && atof(getenv("GMPC_PREWARM_MS")) > 0) {
            gmpc_cfg cw = c;
            cw.nsample = 32; cw.horizon = 8; cw.ndiffuse = 1;
            m->gmw = gmpc_open(&cw);
        }
        static const float STAND[37] = {-0.0083f, 0.0f, 0.2541f, 1.0f, 0.0f, 0.0f, 0.0f, 0.1f, 0.9f, -1.8f, -0.1f, 0.9f, -1.8f,
                                        0.1f, 0.9f, -1.8f, -0.1f, 0.9f, -1.8f};
        static const float lo[3] = {-0.5f, 0.2f, -2.6f}, hi[3] = {0.5f, 1.6f, -1.0f};
        gmpc_input *in = calloc(1, sizeof *in);
        float *st = calloc(37, 4);
        memcpy(st, STAND, sizeof STAND);
        m->gmnodes0 = calloc((size_t)(hn + 1) * 12, 4); m->gmnodes = calloc((size_t)(hn + 1) * 12, 4); m->gmu0 = calloc(12, 4);
        m->steps = hn + 1;
        for (int j = 0; j < 12; j++)
            for (int k = 0; k <= hn; k++) m->gmnodes0[k * 12 + j] = 2 * (STAND[7 + j] - lo[j % 3]) / (hi[j % 3] - lo[j % 3]) - 1;
        m->gmpatch = calloc((size_t)c.map_n * c.map_n, 4);
        m->n = (size_t)c.map_n;
        if (rough) { srand(1); for (int i = 0; i < c.map_n * c.map_n; i++) m->gmpatch[i] = 0.06f * (float)(rand() % 1000) / 1000; }
        in->state = st; in->patch = m->gmpatch; in->vx = 0.5f; in->seed = 1;
        m->gmin = in;
        m->gmdev = calloc(200000, 8); m->gmpre = calloc(200000, 8);
        m->type = MT_GMPC; m->qkind = m->gmcpu ? 0 : KIND_GPU; m->ng = 0;
        add_unit(m, U_GMPC, 0, 0, 0);
        if (getenv("GMPC_SERVE") && !strcmp(getenv("GMPC_SERVE"), m->name)) gm_serve_open(m, hn + 1, c.map_n);
        printf("GMPCMODEL %s mode=%s backend=%s N=%d H=%d nd=%d nsub=%d rough=%d jlim=%d hnode=%d warm=%d open_ms=%.1f", m->name,
               mode[0] >= 'a' && mode[0] <= 'z' ? mode : "-", m->gmsplit ? "split" : m->gmcpu ? "cpu" : "gpu", N, Hh, nd, c.nsub, rough, jl, hn,
               m->gmw != NULL, open_ms);
        if (m->gmsplit) printf(" ng=%d proxy=%s prewake_ms=%s", gmpc_split_ng(m->gm), px_env ? getenv("GMPC_SPLIT_PROXY") : "6",
                               getenv("GMPC_SPLIT_PREWAKE_MS") ? getenv("GMPC_SPLIT_PREWAKE_MS") : "3");
        printf("\n");
    gm_loaded:;
#else
        fprintf(stderr, "k3mm: gmpc model %s needs a build with GM=<runtime/gpu_mpc>\n", m->name); exit(2);
#endif
#ifdef XK_LLM
    } else if (!strcmp(ty, "llm")) {
        load_llm(m, line);
#endif
    } else if (!strcmp(ty, "cg") || !strcmp(ty, "codegen")) {
#ifdef XK_CG
        /* (hw-suite K1 v4) `model NAME cg|codegen [NET]`: a ModelBlaster codegen net compiled into this walker (the registry
         * of xw_codegen_main.py --cli lib); the registry model NAME (a replica name, e.g. yolov8_nano_sh_r2), else NET. Units =
         * its dispatches; the table entry's IMPL selects the registry implementation (e.g. 0 rvv, 1-3 mix_w1/2/4). */
        const xw_codegen *R = xw_cg_lib();
        char nb[64] = "";
        sscanf(line, "model %*s %*s %63s", nb);
        m->cgi = -1;
        for (int i = 0; i < R->n; i++) if (!strcmp(R->m[i].name, m->name)) m->cgi = i;
        for (int i = 0; m->cgi < 0 && nb[0] && i < R->n; i++) if (!strcmp(R->m[i].name, nb)) m->cgi = i;
        if (m->cgi < 0) { fprintf(stderr, "k3mm: cg model %s: not compiled into this walker\n", m->name); exit(2); }
        m->type = MT_CG; m->qkind = 0; m->ng = 0;
        for (int u = 0; u < R->m[m->cgi].job_units; u++) add_unit(m, U_SYNTH, 0, u, 0);
        printf("MMMODEL %s units=%d impls=%d codegen %s\n", m->name, m->nu, R->m[m->cgi].n_impls, R->m[m->cgi].name);
#else
        fprintf(stderr, "k3mm: cg model %s needs a build with CG=<codegen registry>\n", m->name); exit(2);
#endif
    } else if (!strcmp(ty, "su")) {
#ifdef XK_SU
        static int sub;
        if (!sub) { su_set_breath(su_breath_xw); sub = 1; }
        m->su = su_open(strstr(line, " su ") + 4);
        if (!m->su) { fprintf(stderr, "k3mm: su model %s: open failed\n", m->name); exit(2); }
        m->type = MT_SU; m->qkind = 0; m->ng = 0;
        for (int u = 0; u < su_nunits(m->su); u++) add_unit(m, U_SU, 0, u, 0);
        printf("SUMODEL %s kind=%s units=%d\n", m->name, su_kind(m->su), m->nu);
#else
        fprintf(stderr, "k3mm: su model %s needs a build with SU=<libsuite_units>\n", m->name); exit(2);
#endif
    } else if (!strcmp(ty, "emap")) {
#ifdef XK_EMAP
        /* model NAME@K emap FRAMES.bin N RES [FILL_R] (vq-integ): one elevation-map update per job over the recorded frames
         * (EMF1 file of runtime/emap/scripts/record.py, in order, wrapping); NAME@G = the OpenCL backend, a CPU kind = the
         * NEON backend on the entry's hart (1 thread). --dump: emap_bench's record of the last update. */
        int nn = 61, fr = 6;
        double res = 0.04;
        memset(a, 0, sizeof a);
        if (sscanf(line, "model %31s %15s %511s %d %lf %d", m->name, ty, a[0], &nn, &res, &fr) < 5) { fprintf(stderr, "k3mm: bad emap line: %s\n", line); exit(2); }
        FILE *f = fopen(a[0], "rb");
        char mg[4]; int W, Hh, nf; float fovy;
        if (!f || fread(mg, 1, 4, f) != 4 || memcmp(mg, "EMF1", 4) || fread(&W, 4, 1, f) != 1 || fread(&Hh, 4, 1, f) != 1 ||
            fread(&nf, 4, 1, f) != 1 || fread(&fovy, 4, 1, f) != 1 || nf < 1) { fprintf(stderr, "k3mm: emap %s: bad frame file %s\n", m->name, a[0]); exit(2); }
        m->emhdr = malloc((size_t)16 * 4 * nf); m->emdep = malloc((size_t)W * Hh * 4 * nf);
        for (int i = 0; i < nf; i++)
            if (fread(m->emhdr + 16 * i, 4, 16, f) != 16 || fread(m->emdep + (size_t)W * Hh * i, 4, (size_t)W * Hh, f) != (size_t)W * Hh) {
                fprintf(stderr, "k3mm: emap %s: short frame file\n", m->name); exit(2);
            }
        fclose(f);
        emap_cfg c;
        emap_cfg_default(&c);
        c.n = nn; c.res = res; c.W = W; c.H = Hh; c.fovy_deg = fovy; c.fill_r = fr; c.threads = 1;
        const char *at = strrchr(m->name, '@');
        const int gpu = at && at[1] == 'G';
        c.backend = gpu ? EMAP_GPU : EMAP_CPU;
        const int64_t to = mm_now();
        m->em = emap_open(&c);
        if (!m->em) { fprintf(stderr, "k3mm: emap %s: open failed\n", m->name); exit(2); }
        m->emW = W; m->emH = Hh; m->emnf = nf; m->emn = nn;
        m->type = MT_EMAP; m->qkind = gpu ? KIND_GPU : 0; m->ng = 0;
        add_unit(m, U_EMAP, 0, 0, 0);
        printf("EMAPMODEL %s backend=%s frames=%d img=%dx%d n=%d res=%.3f fill_r=%d open_ms=%.1f\n", m->name, gpu ? "gpu" : "cpu", nf, W, Hh,
               nn, res, fr, (double)(mm_now() - to) / 1e6);
#else
        fprintf(stderr, "k3mm: emap model %s needs a build with EM=<runtime/emap>\n", m->name); exit(2);
#endif
    } else if (!strcmp(ty, "vad") || !strcmp(ty, "asr") || !strcmp(ty, "asrn")) {
#ifdef XK_SPEECH
        /* whisper-npu: model NAME asrn WHISPER.bin UTT.wav AUDIO_CTX: the ASR with the encoder on the NPU (a `wenc` model
         * linked to it): unit 0 = whisper.cpp's log-mel + the encoder input window [80][2 AUDIO_CTX] (CPU), unit 1 = the
         * whisper.cpp decode on the wenc output through the external-encoder hook (CPU; cross-attention K / V + decoder).
         * A table runs unit 0, then the wenc job (NPU), then unit 1, as separate entries (any CPU lanes; team width =
         * threads). Event work like asr. --dump: the text. */
        /* model NAME@K vad SILERO.bin STREAM.wav [THR] [ONSET_MODE]: one 32 ms Silero chunk per job (state kept, the stream
         * wraps); a speech onset (first chunk >= THR, default 0.5) requests mode ONSET_MODE of a mode run (-1: none).
         * model NAME@K asr WHISPER.bin UTT.wav [AUDIO_CTX]: one greedy Whisper decode of the utterance per job (the entry's
         * team width = threads, on its CPUs). CPU kinds only. --dump: probabilities of the first pass / the text. */
        float thr = 0.5f;
        int ex = -1;
        memset(a, 0, sizeof a);
        if (sscanf(line, "model %31s %15s %511s %511s %f %d", m->name, ty, a[0], a[1], &thr, &ex) < 4) { fprintf(stderr, "k3mm: bad %s line: %s\n", ty, line); exit(2); }
        const int64_t to = mm_now();
        if (ty[0] == 'v') {
            m->sp = xs_vad_open(a[0], a[1], 1);
            m->spthr = thr; m->spmode = ex;
            m->type = MT_VAD;
            add_unit(m, U_VAD, 0, 0, 0);
        } else if (!strcmp(ty, "asrn")) {
            m->sp = xs_asr_open(a[0], a[1], (int)thr);
            m->type = MT_ASR; m->spx = 1;
            add_unit(m, U_ASR, 0, 0, 1);
            add_unit(m, U_ASR, 0, 0, 2);
        } else {
            m->sp = xs_asr_open(a[0], a[1], (int)thr);
            m->type = MT_ASR;
            add_unit(m, U_ASR, 0, 0, 0);
        }
        if (!m->sp) { fprintf(stderr, "k3mm: %s %s: open failed\n", ty, m->name); exit(2); }
        m->qkind = 0; m->ng = 0;
        printf("SPEECHMODEL %s %s model=%s wav=%s %s=%g onset_mode=%d open_ms=%.1f\n", m->name, ty, a[0], a[1], ty[0] == 'v' ? "thr" : "audio_ctx",
               (double)thr, ex, (double)(mm_now() - to) / 1e6);
#else
        fprintf(stderr, "k3mm: %s model %s needs a build with SP=<speech build>\n", ty, m->name); exit(2);
#endif
    } else if (!strcmp(ty, "warm")) {
        /* model NAME@K warm US (vq-integ): the warm primitive as a job, for prewarm entries ahead of a predicted job and for
         * keep-warm entries in a mode table. @G: a GPU spin kernel of about US (blocking); @H: the NPU early-wakeup packet
         * (DSP polls for US); a CPU kind: every member of the entry's team spins US. */
        int us = 500;
        if (sscanf(line, "model %31s %15s %d", m->name, ty, &us) < 3) { fprintf(stderr, "k3mm: bad warm line: %s\n", line); exit(2); }
        const char *at = strrchr(m->name, '@');
        m->n = (size_t)us;
        m->type = MT_WARM; m->ng = 0;
        m->qkind = at && at[1] == 'G' ? KIND_GPU : (at && at[1] == 'H' ? KIND_HTP : 0);
#ifdef XK_AOCL
        if (m->qkind == KIND_GPU && xw_gwarm_init()) { fprintf(stderr, "k3mm: warm %s: GPU init failed\n", m->name); exit(2); }
#else
        if (m->qkind == KIND_GPU) { fprintf(stderr, "k3mm: warm %s: GPU warm needs -DXK_AOCL\n", m->name); exit(2); }
#endif
#ifdef XK_HTP
        if (m->qkind == KIND_HTP) htp_init_once();
#else
        if (m->qkind == KIND_HTP) { fprintf(stderr, "k3mm: warm %s: NPU warm needs -DXK_HTP\n", m->name); exit(2); }
#endif
        add_unit(m, U_WARM, 0, 0, 0);
        printf("WARMMODEL %s kind=%s us=%d\n", m->name, m->qkind == KIND_GPU ? "gpu" : m->qkind == KIND_HTP ? "npu" : "cpu", us);
    } else if (!strcmp(ty, "gddpm")) {
#ifdef XK_G16
        /* model NAME gddpm WEIGHTS.w WIN.bin SCHED.bin TEMB.bin: re-scan (no ATTN / ROWQ fields); one dlm16 context per model */
        memset(a, 0, sizeof a);
        if (sscanf(line, "model %31s %15s %511s %511s %511s %511s", m->name, ty, a[0], a[1], a[2], a[3]) != 6) {
            fprintf(stderr, "k3mm: bad gddpm line: %s\n", line); exit(2);
        }
        dlm16_ctx *G = dlm16_open(a[0], getenv("G16_OPTS"));
        if (!G) { fprintf(stderr, "k3mm: gddpm %s: dlm16_open failed\n", m->name); exit(2); }
        int64_t sb, tbz;
        m->win = mbpi_read_file(a[1], &sz);
        m->sch = mbpi_read_file(a[2], &sb);
        m->temb = mbpi_read_file(a[3], &tbz);
        m->steps = (int)(sb / (6 * 8));
        m->n = 192; m->ne = 256; m->nc = 360;
        if ((size_t)sz < (m->nc + m->n + (size_t)m->steps * m->n) * 4) { fprintf(stderr, "k3mm: gddpm %s: short window file\n", m->name); exit(2); }
        if (dlm16_set_sched(G, m->sch, m->steps, m->temb, (int)(tbz / (m->ne * 4)))) exit(2);
        m->x = malloc(m->n * 4);
        m->xg = G; m->type = MT_GDDPM; m->qkind = KIND_GPU; m->ng = 0;
        m->xn_in = 0; m->xn_out = 0;
        add_unit(m, U_GLUE, 0, 0, GL_G_INIT);
        for (int st = 0; st < m->steps; st++) add_unit(m, U_XOP, 0, st, 0);
        printf("G16MODEL %s gddpm steps=%d units=%d\n", m->name, m->steps, m->nu);
#else
        fprintf(stderr, "k3mm: gddpm model %s needs -DXK_G16\n", m->name); exit(2);
#endif
    } else if (!strcmp(ty, "hrun") || !strcmp(ty, "grun") || !strcmp(ty, "wenc")) {
        /* whisper-npu: model NAME@H wenc PLAN_PREFIX ASRN_NAME: the Whisper encoder plan (ModelBlaster whisper_tiny_enc) as
         * an hrun model whose input is the asrn model's encoder input window (its unit 0) and whose output glue (last unit)
         * hands [T][384] to that model's decode (its unit 1); the asrn line comes first. Mark it `event` in the models file. */
        char pp[3][560];
        snprintf(pp[0], sizeof pp[0], "%s.plan", a[0]); snprintf(pp[1], sizeof pp[1], "%s.wblob", a[0]);
        snprintf(pp[2], sizeof pp[2], "%s.cblob", a[0]);
        /* field layout: model NAME hrun PLAN_PREFIX INPUT.bin (no ATTN / ROWQ): re-scan */
        memset(a, 0, sizeof a);
        if (sscanf(line, "model %31s %15s %511s %511s", m->name, ty, a[0], a[1]) != 4) { fprintf(stderr, "k3mm: bad line: %s\n", line); exit(2); }
        snprintf(pp[0], sizeof pp[0], "%s.plan", a[0]); snprintf(pp[1], sizeof pp[1], "%s.wblob", a[0]);
        snprintf(pp[2], sizeof pp[2], "%s.cblob", a[0]);
        m->ng = 0;
        int wl = -1;
        if (ty[0] == 'w') {
#ifdef XK_SPEECH
            for (int q = 0; q < g_nmodels; q++)
                if (!strcmp(g_models[q].name, a[1]) && g_models[q].type == MT_ASR && g_models[q].spx) wl = q;
#endif
            if (wl < 0) { fprintf(stderr, "k3mm: wenc %s: no asrn model %s before it\n", m->name, a[1]); exit(2); }
        } else {
            m->in = mbpi_read_file(a[1], &sz);
            m->insz = sz;
        }
        int nops = 0;
        if (ty[0] == 'h' || ty[0] == 'w') {
#ifdef XK_HTP
            htp_init_once();
            htp_graph *G = htp_load(pp[0], pp[1], pp[2], m->name);
            htp_prepare(G);
            m->xunsafe = htp_cut_map(G, m->name);
            m->xg = G; m->type = MT_HRUN; m->qkind = KIND_HTP; nops = G->g.n_ops;
            m->xn_in = G->g.n_in; m->xn_out = G->g.n_out;
            for (int i = 0; i < m->xn_in; i++) m->xin_b[i] = htp_tbytes(G, G->g.inputs[i]);
            for (int i = 0; i < m->xn_out; i++) m->xout_b[i] = htp_tbytes(G, G->g.outputs[i]);
            printf("HTPMODEL %s ops=%d cpu_fallback_ops=%d\n", m->name, nops, G->nfallback);
#ifdef XK_SPEECH
            if (wl >= 0) {
                const int T = xs_asr_enc_ctx(g_models[wl].sp);
                if (m->xn_in != 1 || m->xn_out < 1 || m->xin_b[0] != (size_t)80 * 2 * T * 4 || m->xout_b[0] != (size_t)T * 384 * 4) {
                    fprintf(stderr, "k3mm: wenc %s: plan io %zu -> %zu bytes, asrn %s needs %d -> %d\n", m->name, m->xin_b[0],
                            m->xout_b[0], a[1], 80 * 2 * T * 4, T * 384 * 4); exit(2);
                }
                m->wlink = wl;
                printf("WENCMODEL %s asrn=%s T=%d\n", m->name, a[1], T);
            }
#endif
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
        if (wl >= 0) add_unit(m, U_GLUE, 0, 0, GL_W_OUT);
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
    if (m->xunsafe || m->type == MT_HCHUNK)   /* htp cut map: a cut before the U_XOP unit of op i (i > 0) of any step */
        for (int u = 0; u < m->nu; u++) {
            const uint8_t *xm = m->type == MT_HCHUNK ? m->xun3[m->u[u].graph] : m->xunsafe;
            if (xm && m->u[u].type == U_XOP && m->u[u].op > 0 && xm[m->u[u].op]) m->unsafe[u] = 1;
        }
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
#ifdef XK_LLM
    if (m->type == MT_LLM && (m->prepared[kind] || (m->kinds_used && !(m->kinds_used & (1 << kind))))) return;   /* only the used kinds */
#endif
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
#if defined(XK_LLM) && defined(XW_INTERP_OLD_MB)
        if (m->type == MT_LLM && m->llm->wmap) xw_wmap_release(&m->g[i][kind]);   /* WMAP: this graph's raw pages, right after its prepare */
#endif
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
#ifdef XK_LLM
    if (m->type == MT_LLM && !m->llm->kvready) llm_prefill(m, kind);   /* KV_PREFIX '-': the prefix on this copy, before the run */
#ifdef XW_INTERP_OLD_MB
    if (m->type == MT_LLM && m->llm->wmap) {        /* WMAP 1: the raw weight pages (all copies share one wblob per graph) */
        for (int i = 0; i < m->ng; i++) xw_wmap_release(&m->g[i][0]);
        m->llm->released++;
    }
#endif
#endif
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
                } else if (im == 2 && g->ops[i].nfused && g->ops[i].kind != K_QUANTIZE_ROWS_S8 && !getenv("XW_NFUSED_OPEN")) {
                    /* vq-offload: a --neon-h16 epilogue consumer or sibling linear computed in an EARLIER op's dispatch
                     * (kern_neon hlin_fuse, nfused = 1): only the cut right before it separates it from that op; it opens
                     * no chain (C658 a: as a chain opener it made every cut up to the next attention op unsafe) */
                    m->unsafe[u + i] = 1;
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
extern int (*xw_nunits_fn)(int model) __attribute__((weak));   /* (suite-ports) table U1 -1 */
static int su_nunits_model(int model) { return g_models[model].nu; }
/* Q566 shed classes from the models file (`shed NAME CLASS`) */
static char g_shed_name[MM_MAXM][32];
static int g_shed_cls[MM_MAXM], g_nshed;
static int ex_shed_class(void *c, int model)
{   /* models file > control model kinds (0) > no opinion (-1: the core's rate-monotonic rank) */
    (void)c;
    char nm[48];
    snprintf(nm, sizeof nm, "%s", g_models[model].name);
    if (strchr(nm, '@')) *strchr(nm, '@') = 0;
    for (int i = 0; i < g_nshed; i++)
        if (!strcmp(g_shed_name[i], nm)) return g_shed_cls[i];
    const int t = g_models[model].type;
    return t == MT_DDPM || t == MT_HDDPM || t == MT_GDDPM || t == MT_QDDPM || t == MT_GMPC ? 0 : -1;
}
/* events: models-file `event NAME` lines (table node or model name, without @K) and every asr model */
static char g_event_name[MM_MAXM][32];
static int g_nevent;
static _Atomic int g_event_fails;
static int ex_is_event(void *c, int model, const char *node)
{
    (void)c;
    char nm[48];
    snprintf(nm, sizeof nm, "%s", g_models[model].name);
    if (strchr(nm, '@')) *strchr(nm, '@') = 0;
    for (int i = 0; i < g_nevent; i++)
        if (!strcmp(g_event_name[i], nm) || !strcmp(g_event_name[i], node)) return 1;
    return g_models[model].type == MT_ASR;
}
/* events: the robot layer's hook (stub): count the failed commands; EVENTFAIL line at the end of the run */
static void ex_event_failed(void *c, int model, int node, int inst, int epoch)
{
    (void)c; (void)model; (void)node; (void)inst; (void)epoch;
    atomic_fetch_add_explicit(&g_event_fails, 1, memory_order_relaxed);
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
#ifdef XK_CG
    if (m->type == MT_CG) {             /* (hw-suite K1 v4) codegen net: the registry's implementations */
        const xw_cg_model *g = &xw_cg_lib()->m[m->cgi];
        if (accel) return "entry kind has no implementation of its model";
        if (impl < 0 || impl >= g->n_impls) return "entry impl";
        if (u0 < 0 || u1 > g->n_units || u0 >= u1) return "entry unit range";
        g_models[model].kinds_used |= 1 << kind;
        return NULL;
    }
#endif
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

/* vq-offload (2026-12-02): cross-kind op-range hand-off. A node's entries resolve to NAME@K by the entry's kind
 * (model_for_kind), so one job of a network may run some op ranges on the NPU (NAME@H, hrun) and others on a CPU kind
 * (NAME@B / NAME@L, run) or the GPU (NAME@G, grun) when those models load the SAME plan (same op / tensor numbering,
 * unit u = op u - 1). Each model has its own tensors (htp arena, CPU buffers, aocl SVM), so the walker tracks, per node,
 * which model holds the current value of every tensor (the model that ran the range writing it; graph inputs: the model
 * that ran the input glue). Before a range [o0, o1) runs on model M, its live-in tensors (non-constant tensors that an op
 * of the range reads before any op of the range writes them; views resolved to their base) held by another model are
 * copied to M, inside the entry (the hand-off is part of the entry's measured time). Same-model continuations copy
 * nothing; independent ranges of one job (a DAG of groups, e.g. CLIPSeg's per-prompt decoder branches) may run on
 * different kinds at once and are merged by the range that reads both. XLINK reports the copies. hrun <-> run copies
 * are host memcpy (the cDSP is IO-coherent); grun tensors go through SVM map / unmap. */
#define XL_MAXNODE 64
static uint32_t *g_xl_own[XL_MAXNODE];      /* per tensor: bit q = model q holds the current value */
static int g_xl_home[XL_MAXNODE];
static long g_xl_n;
static double g_xl_bytes, g_xl_ns;
static mbpi_graph *xl_graph(mm_model *m)
{
    if (m->type == MT_RUN) return &m->g[0][0];
#ifdef XK_HTP
    if (m->type == MT_HRUN) return &((htp_graph *)m->xg)->g;
#endif
#ifdef XK_AOCL
    if (m->type == MT_GRUN) return (mbpi_graph *)xk_aocl_k3graph((xk_aocl_graph *)m->xg);
#endif
    return NULL;
}
/* NAME@K siblings are linked only when they load the same plan (same op / tensor counts and tensor sizes): a node may
 * also map to different plans per kind (e.g. yolo@H = the NPU cnn plan, yolo@G = the aocl plan), which never share a job */
static int xl_same_plan(mm_model *a, mm_model *b)
{
    mbpi_graph *ga = xl_graph(a), *gb = xl_graph(b);
    if (!ga || !gb || ga->n_ops != gb->n_ops || ga->n_tensors != gb->n_tensors) return 0;
    for (int t = 0; t < ga->n_tensors; t++) if (tb(ga, t) != tb(gb, t)) return 0;
    return 1;
}
static int xl_base(mbpi_graph *g, int t) { while (g->t[t].kind == TK_ALIAS) t = (int)g->t[t].a; return t; }
/* live-in base tensors of ops [o0, o1) (cached per model: up to 8 ranges; -1 terminated) */
#define XL_NC 8
static int *xl_livein(mm_model *m, mbpi_graph *g, int o0, int o1)
{
    static int *cache[MM_MAXM][XL_NC];
    static int ck0[MM_MAXM][XL_NC], ck1[MM_MAXM][XL_NC], cnext[MM_MAXM];
    const int mi = (int)(m - g_models);
    for (int k = 0; k < XL_NC; k++) if (cache[mi][k] && ck0[mi][k] == o0 && ck1[mi][k] == o1) return cache[mi][k];
    uint8_t *wr = calloc((size_t)g->n_tensors, 1), *in = calloc((size_t)g->n_tensors, 1);
    for (int o = o0; o < o1; o++) {
        for (int j = 0; j < g->ops[o].nin; j++) {
            const int t = xl_base(g, g->ops[o].in[j]);
            if (g->t[t].kind == TK_BUF && !wr[t]) in[t] = 1;
        }
        for (int j = 0; j < g->ops[o].nout; j++) wr[xl_base(g, g->ops[o].out[j])] = 1;
    }
    int n = 0;
    for (int t = 0; t < g->n_tensors; t++) n += in[t];
    int *l = malloc(sizeof(int) * (size_t)(n + 1)), k = 0;
    for (int t = 0; t < g->n_tensors; t++) if (in[t]) l[k++] = t;
    l[k] = -1;
    free(wr); free(in);
    const int slot = cnext[mi]++ % XL_NC;
    free(cache[mi][slot]);
    cache[mi][slot] = l; ck0[mi][slot] = o0; ck1[mi][slot] = o1;
    return l;
}
static void xl_count(size_t tot, int64_t t0, const xw_call *c, const char *what, int o0, int o1)
{
    __atomic_fetch_add(&g_xl_n, 1, __ATOMIC_RELAXED);
    g_xl_bytes += (double)tot;               /* report only (racy sums are fine) */
    g_xl_ns += (double)(mm_now() - t0);
    if (g_units) printf("XLCOPY node=%d %s ops=%d-%d bytes=%zu us=%.1f\n", c->node, what, o0, o1, tot, (mm_now() - t0) / 1e3);
}
static void xl_handoff(const xw_call *c)
{
    if (c->node < 0 || c->node >= XL_MAXNODE) return;
    static int8_t sib[MM_MAXM];               /* 0 unknown, 1 has a NAME@K sibling of another kind, 2 none */
    if (!sib[c->model]) {
        char b0[48], b1[48];
        snprintf(b0, sizeof b0, "%s", g_models[c->model].name);
        if (strchr(b0, '@')) *strchr(b0, '@') = 0;
        sib[c->model] = 2;
        for (int q = 0; q < g_nmodels; q++) {
            snprintf(b1, sizeof b1, "%s", g_models[q].name);
            if (strchr(b1, '@')) *strchr(b1, '@') = 0;
            if (q != c->model && !strcmp(b0, b1) && strchr(g_models[q].name, '@') && xl_same_plan(&g_models[q], &g_models[c->model]))
                sib[c->model] = 1;
        }
    }
    if (sib[c->model] != 1) return;
    static FILE *xlsave;
    static pthread_mutex_t xlmu = PTHREAD_MUTEX_INITIALIZER;
    static int xls_init;
    if (!__atomic_load_n(&xls_init, __ATOMIC_ACQUIRE)) {
        pthread_mutex_lock(&xlmu);
        if (!xls_init) { if (getenv("XW_XLSAVE")) xlsave = fopen(getenv("XW_XLSAVE"), "wb"); __atomic_store_n(&xls_init, 1, __ATOMIC_RELEASE); }
        pthread_mutex_unlock(&xlmu);
    }
    static int off = -1;                      /* XW_XLINK=0: no copies (negative control of the host test) */
    if (off < 0) off = getenv("XW_XLINK") && !atoi(getenv("XW_XLINK"));
    if (off) return;
    mm_model *dst = &g_models[c->model];
    mbpi_graph *gd = xl_graph(dst);
    if (!gd) return;
    uint32_t *own = g_xl_own[c->node];
    if (!own) {
        own = g_xl_own[c->node] = calloc((size_t)gd->n_tensors, 4);
        g_xl_home[c->node] = -1;              /* home = a non-grun sibling (NAME@H first): GPU live-outs are pushed there */
        char b0[48], b1[48];
        snprintf(b0, sizeof b0, "%s", dst->name);
        if (strchr(b0, '@')) *strchr(b0, '@') = 0;
        for (int q = 0; q < g_nmodels; q++) {
            snprintf(b1, sizeof b1, "%s", g_models[q].name);
            if (strchr(b1, '@')) *strchr(b1, '@') = 0;
            if (strcmp(b0, b1) || g_models[q].type == MT_GRUN || !xl_same_plan(&g_models[q], dst)) continue;
            if (g_xl_home[c->node] < 0 || g_models[q].type == MT_HRUN) g_xl_home[c->node] = q;
        }
    }
    const uint32_t me = 1u << c->model;
    const int o0 = c->u0 > 0 ? c->u0 - 1 : 0, o1 = c->u1 - 1 < gd->n_ops ? c->u1 - 1 : gd->n_ops;
    if (c->u0 == 0) {                         /* job start: the input glue writes the inputs on this model */
        memset(own, 0, (size_t)gd->n_tensors * 4);
        for (int i = 0; i < gd->n_in; i++) own[xl_base(gd, gd->inputs[i])] = me;
    } else {
        const int64_t t0 = mm_now();
        size_t tot = 0;
        int ncp = 0, gpu = 0;
        static __thread int cp[4096];
        for (const int *l = xl_livein(dst, gd, o0, o1); *l >= 0; l++) {
            const int t = *l;
            const uint32_t h = __atomic_load_n(&own[t], __ATOMIC_ACQUIRE);
            if (!h || (h & me)) continue;
            int sm = -1;                          /* a holder; a host-side one first (grun reads need an SVM copy) */
            for (int q = 0; q < MM_MAXM; q++)
                if (h & (1u << q)) { if (sm < 0 || g_models[sm].type == MT_GRUN) sm = q; }
            mm_model *src = &g_models[sm];
            mbpi_graph *gs = xl_graph(src);
            if (!gs || gs->n_ops != gd->n_ops || gs->n_tensors != gd->n_tensors || tb(gs, t) != tb(gd, t)) {
                fprintf(stderr, "k3mm: xlink %s -> %s: not the same plan\n", src->name, dst->name);
                _exit(2);
            }
            const size_t nb = tb(gd, t);
#ifdef XK_AOCL
            if (src->type == MT_GRUN && dst->type == MT_GRUN) { fprintf(stderr, "k3mm: xlink grun -> grun\n"); _exit(2); }
            if (src->type == MT_GRUN) { xk_aocl_tcopy((xk_aocl_graph *)src->xg, t, gd->t[t].data, 0); gpu = 1; }
            else if (dst->type == MT_GRUN) { xk_aocl_tcopy((xk_aocl_graph *)dst->xg, t, gs->t[t].data, 1); gpu = 1; }
            else
#endif
                memcpy(gd->t[t].data, gs->t[t].data, nb);
            if (ncp < 4096) cp[ncp++] = t | (sm << 20);
            __atomic_fetch_or(&own[t], me, __ATOMIC_ACQ_REL);
            tot += nb;
        }
#ifdef XK_AOCL
        if (gpu) xk_aocl_sync();               /* one wait for all the tensors' SVM copies */
#endif
        if (xlsave && ncp) {                   /* XW_XLSAVE=FILE: every copied tensor as [int64 id, int64 bytes, bytes] */
            pthread_mutex_lock(&xlmu);
            for (int i = 0; i < ncp; i++) {
                const int t = cp[i] & 0xfffff, sm = cp[i] >> 20;
                const int64_t hh[2] = {t, (int64_t)tb(gd, t)};
                fwrite(hh, 8, 2, xlsave);
                fwrite(dst->type == MT_GRUN ? xl_graph(&g_models[sm])->t[t].data : gd->t[t].data, 1, (size_t)hh[1], xlsave);
            }
            pthread_mutex_unlock(&xlmu);
        }
        if (tot) xl_count(tot, t0, c, dst->name, o0, o1);
    }
    for (int o = o0; o < o1; o++)
        for (int j = 0; j < gd->ops[o].nout; j++) __atomic_store_n(&own[xl_base(gd, gd->ops[o].out[j])], me, __ATOMIC_RELEASE);
}
/* after a grun range (GPU still awake, in the GPU entry): its live-outs (written in the range, read by a later op or graph
 * outputs) are copied to the home model, so consumers on other kinds read them from host memory (XW_XLPUSH=0: off) */
static void xl_push(const xw_call *c)
{
#ifdef XK_AOCL
    if (c->node < 0 || c->node >= XL_MAXNODE || !g_xl_own[c->node] || g_xl_home[c->node] < 0) return;
    mm_model *m = &g_models[c->model];
    if (m->type != MT_GRUN) return;
    static int off = -1;
    if (off < 0) off = (getenv("XW_XLPUSH") && !atoi(getenv("XW_XLPUSH"))) || (getenv("XW_XLINK") && !atoi(getenv("XW_XLINK")));
    if (off) return;
    mbpi_graph *gm = xl_graph(m), *gh = xl_graph(&g_models[g_xl_home[c->node]]);
    uint32_t *own = g_xl_own[c->node];
    const int o0 = c->u0 > 0 ? c->u0 - 1 : 0, o1 = c->u1 - 1 < gm->n_ops ? c->u1 - 1 : gm->n_ops;
    const int64_t t0 = mm_now();
    uint8_t *w = calloc((size_t)gm->n_tensors, 1);
    for (int o = o0; o < o1; o++) for (int j = 0; j < gm->ops[o].nout; j++) w[xl_base(gm, gm->ops[o].out[j])] = 1;
    uint8_t *lo = calloc((size_t)gm->n_tensors, 1);
    for (int o = o1; o < gm->n_ops; o++) for (int j = 0; j < gm->ops[o].nin; j++) { const int t = xl_base(gm, gm->ops[o].in[j]); if (w[t]) lo[t] = 1; }
    for (int i = 0; i < gm->n_out; i++) { const int t = xl_base(gm, gm->outputs[i]); if (w[t]) lo[t] = 1; }
    size_t tot = 0;
    for (int t = 0; t < gm->n_tensors; t++)
        if (lo[t] && gm->t[t].kind == TK_BUF) { xk_aocl_tcopy((xk_aocl_graph *)m->xg, t, gh->t[t].data, 0); tot += tb(gm, t); }
    if (tot) xk_aocl_sync();
    const uint32_t hb = 1u << g_xl_home[c->node];
    for (int t = 0; t < gm->n_tensors; t++) if (lo[t] && gm->t[t].kind == TK_BUF) __atomic_fetch_or(&own[t], hb, __ATOMIC_ACQ_REL);
    free(w); free(lo);
    if (tot) xl_count(tot, t0, c, "push", o0, o1);
#else
    (void)c;
#endif
}

/* vq-offload: XW_DUMPALL=PREFIX: the outputs of every completed job of a run / hrun / grun model appended to
 * PREFIX.MODEL.all (the model that ran the job's last range), e.g. 24 eval frames with XW_INCYCLE for accuracy */
static void xl_dumpall(mm_model *m)
{
    static int on = -1;
    if (on < 0) on = getenv("XW_DUMPALL") != NULL;
    if (!on || (m->type != MT_RUN && m->type != MT_HRUN && m->type != MT_GRUN)) return;
    char p[600];
    snprintf(p, sizeof p, "%s.%s.all", getenv("XW_DUMPALL"), m->name);
    FILE *f = fopen(p, "ab");
    if (!f) return;
    if (m->type == MT_RUN) {
        mbpi_graph *G = &m->g[0][0];
        for (int o = 0; o < G->n_out; o++) fwrite(G->t[G->outputs[o]].data, 1, tb(G, G->outputs[o]), f);
    } else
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
    fclose(f);
}
static void ex_run(void *ctx, const xw_call *c)
{
    (void)ctx;
    const int model = c->model, kind = c->kind, impl = c->impl, u0 = c->u0, u1 = c->u1;
    xw_team *team = c->team;
    xl_handoff(c);
#ifdef XK_CG
    if (g_models[model].type == MT_CG) {   /* (hw-suite K1 v4) the codegen executor's run on the registry model */
        static xw_exec cgx; static int cgx_ok;
        if (!cgx_ok) { xw_codegen_exec((xw_codegen *)xw_cg_lib(), &cgx); cgx_ok = 1; }
        xw_call c2 = *c;
        c2.model = g_models[model].cgi;
        cgx.run(cgx.ctx, &c2);
        g_models[model].nexec++;
        xl_push(c);
        return;
    }
#endif
    /* the prepared copy: kind 0 -> 0; kind 1 -> 1 (without --dc-mix a dc model's copy 1 is its dc copy), --dc-mix
     * impl 1 -> the dc copy 2; accelerator kinds keep their kind (unit types decide) */
    const int copy = kind >= KIND_HTP ? kind : !kind ? 0 : (g_dc_mix && impl ? 2 : 1);
    if (team != t_solo) {
        mbpi_cur_team = team;
        run_units(&g_models[model], copy, u0, u1);
        mbpi_cur_team = t_solo;
    } else run_units(&g_models[model], copy, u0, u1);
    xl_push(c);
    if (u1 == g_models[model].nu) xl_dumpall(&g_models[model]);
}
static double g_mode_prewarm_us;
static uint8_t g_mode_kinds[64];
static long g_mode_prewarms;
static void ex_mode_prewarm(void *c, int mode)
{   /* vq-integ: on a mode request (e.g. voice onset), non-blocking warm actions for the devices of the new mode */
    (void)c;
    if (g_mode_prewarm_us <= 0 || mode < 0 || mode >= 64) return;
#ifdef XK_AOCL
    if (g_mode_kinds[mode] & 1) xw_gwarm_run(g_mode_prewarm_us, 0);
#endif
#ifdef XK_HTP
    if ((g_mode_kinds[mode] & 2) && g_htp_inited) {
        pthread_mutex_lock(&g_htp_mu);
        htp_early_wakeup((uint32_t)g_mode_prewarm_us);
        pthread_mutex_unlock(&g_htp_mu);
    }
#endif
    g_mode_prewarms++;
}
static int64_t ex_team_prewake_ns(void *c, int model)
{   /* vq-integ2: the gmpc split form's CPU team spins GMPC_SPLIT_PREWAKE_MS (default 3) before each gated release */
    (void)c;
    const mm_model *m = &g_models[model];
    if (!m->gmsplit || m->gsv) return 0;
    static double lead = -1;
    if (lead < 0) lead = getenv("GMPC_SPLIT_PREWAKE_MS") ? atof(getenv("GMPC_SPLIT_PREWAKE_MS")) : 3.0;
    return (int64_t)(lead * 1e6);
}
static void ex_team_prewake(void *c, int model)
{   /* vq-integ2: the split's GPU proxy spins again from the team prewake on */
    (void)c;
#ifdef XK_GMPC
    if (g_models[model].gmsplit && g_models[model].gm) gmpc_prewake(g_models[model].gm);
#else
    (void)model;
#endif
}
static void ex_table_report(void *c)
{
    (void)c;
    for (int i = 0; i < g_nmodels; i++)
        if (g_models[i].type == MT_SYNTH)
            printf("SYNTH %s bad_items=%ld\n", g_models[i].name, (long)atomic_exchange(&g_models[i].synth_bad, 0));
        else if (g_models[i].type == MT_VAD) printf("VADSTAT %s chunks=%llu onsets=%ld\n", g_models[i].name, (unsigned long long)g_models[i].nexec, g_models[i].spnon);
    if (g_mode_prewarms) printf("MODEPREWARM requests=%ld us=%.0f\n", g_mode_prewarms, g_mode_prewarm_us);
}

/* the interpreter's team hooks (mbpi_parallel / mbpi_pool_size / mbpi_pool_is_static inside a walker) */
int mbpi_team_size(void *t) { return xw_team_size((xw_team *)t); }
void mbpi_team_parallel(void *t, int64_t n, int64_t grain, mbpi_range_fn fn, void *ctx)
{
    xw_team_parallel((xw_team *)t, n, grain, (xw_range_fn)fn, ctx);
}
int mbpi_team_static(void) { return xw_team_static(); }
int xw_team_contig(void);
int k3mm_team_contig(void) { return xw_team_contig(); }   /* (k1-vipl) plan interpreter k3_pool_contig() */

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
/* --power 1 (VENTUNO Q): board input power from the INA232 (hwmon "ina232" power1_input, uW, ~35 ms update) sampled
 * every 20 ms on a thread, as harness_hexagon's HTP_PWR: an idle period of --power-idle-s (2) seconds after the models are
 * loaded (accelerator votes held, no work), then the measured window of each table */
static char g_pwr_path[256];
static volatile int g_pwr_on;
static double g_pwr_sum, g_pwr_idle_w, g_pwr_win_w;
static long g_pwr_n, g_pwr_win_n;
static pthread_t g_pwr_tid;
static void *pwr_thread(void *arg)
{
    (void)arg;
    while (g_pwr_on) {
        FILE *f = fopen(g_pwr_path, "r");
        long v = 0;
        if (f) { if (fscanf(f, "%ld", &v) != 1) v = 0; fclose(f); }
        g_pwr_sum += v / 1e6;
        g_pwr_n++;
        usleep(20000);
    }
    return NULL;
}
static int pwr_find(void)
{
    for (int i = 0; i < 32 && !g_pwr_path[0]; i++) {
        char nm[128], buf[64] = "";
        snprintf(nm, sizeof nm, "/sys/class/hwmon/hwmon%d/name", i);
        FILE *f = fopen(nm, "r");
        if (!f) continue;
        if (fgets(buf, sizeof buf, f) && !strncmp(buf, "ina232", 6))
            snprintf(g_pwr_path, sizeof g_pwr_path, "/sys/class/hwmon/hwmon%d/power1_input", i);
        fclose(f);
    }
    return g_pwr_path[0] != 0;
}
static void pwr_start(void) { g_pwr_sum = 0; g_pwr_n = 0; g_pwr_on = 1; pthread_create(&g_pwr_tid, NULL, pwr_thread, NULL); }
static double pwr_stop(void) { g_pwr_on = 0; pthread_join(g_pwr_tid, NULL); return g_pwr_n ? g_pwr_sum / g_pwr_n : 0; }
static int g_power;
#ifdef XK_HTP
static int64_t g_win_held[2], g_win_t[2];
static uint64_t g_win_dsp[2];
#endif
static void hk_window(void *c, int t, int which)
{
    (void)c;
    if (g_power && which == 0) pwr_start();
    if (g_power && which == 1) { g_pwr_win_w = pwr_stop(); g_pwr_win_n = g_pwr_n; }
#ifdef XK_HTP
    if (which == 0 || which == 1) { g_win_held[which] = g_htp_held_ns; g_win_dsp[which] = htp_dsp_ticks; g_win_t[which] = mm_now(); }
#endif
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
    int f32, any;                   /* k3-rocky: fp32 wire tensors (bit exact, both ways); any = the input goes to every
                                       listed model and each completed job of any of them is one wire job (its output) */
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
        for (int j = i + 1; j < nt; j++) {          /* k3-rocky options after the model list */
            if (!strcmp(tok[j], "f32")) v->f32 = 1;
            else if (!strcmp(tok[j], "any")) v->any = 1;
            else xws_die("serve: unknown option", tok[j]);
        }
        int64_t gout = 0;
        for (int k = 0; k < v->nm; k++) {
            mm_model *m = &g_models[v->mi[k]];
            mbpi_graph *G = &m->g[0][0];
            int64_t gin = 0;
#ifdef XK_GMPC
            if (m->type == MT_GMPC) {                /* k3-rocky: a gmpc ih request record in, nodes | u0 out */
                if (!m->ihreq || !v->f32) xws_die("serve: a gmpc wire model must be an ih form on an f32 wire:", m->name);
                if ((int64_t)(m->ihrec / 4) != v->win_n || v->wout_n != (int64_t)m->steps * 12 + 12)
                    xws_die("serve: gmpc wire in = the request record, out = nodes + u0:", m->name);
                if (!m->wlive) m->wlive = calloc(m->ihrec, 1);
                if (!v->any || k == 0) gout += v->wout_n;
                continue;
            }
#endif
#ifdef XK_EMAP
            if (m->type == MT_EMAP) {                /* k3-rocky: pose 16 + depth W x H in; h, var n x n, cx cy (f64 bits), npts out */
                const int64_t nn = (int64_t)m->emn * m->emn;
                if (!v->f32) xws_die("serve: an emap wire model needs an f32 wire:", m->name);
                if (v->win_n != 16 + (int64_t)m->emW * m->emH || v->wout_n != 2 * nn + 5)
                    xws_die("serve: emap wire in = pose 16 + depth W x H, out = h + var + 4 (cx cy f64) + npts:", m->name);
                if (!m->wlive) m->wlive = calloc((size_t)v->win_n, 4);
                if (!v->any || k == 0) gout += v->wout_n;
                continue;
            }
#endif
            if (m->type == MT_DDPM) {                /* one record: cond nc + x_init n + noise steps x n; out x (n) */
                if ((int64_t)(m->nc + m->n + (size_t)m->steps * m->n) != v->win_n)
                    xws_die("serve: a ddpm wire input must be cond + x_init + steps x noise elements:", m->name);
                if (v->f32 && !m->wlive) m->wlive = calloc((size_t)v->win_n, 4);   /* k3-rocky: live student (f32 wire) */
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
        if (v->any) gout = v->wout_n;                /* any: each model's output alone (checked per kind above) */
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
    if (m->wlive) { memcpy(m->wlive, src, (size_t)n * 4); m->wlive_set = 1; return; }    /* gmpc ih / emap */
    memcpy(m->type == MT_DDPM ? (void *)m->win : (void *)m->in, src, (size_t)n * 4);
}
static int64_t sv_out(int mi, float *dst)
{
    mm_model *m = &g_models[mi];
    if (m->type == MT_DDPM) { memcpy(dst, m->x, m->n * 4); return (int64_t)m->n; }
#ifdef XK_GMPC
    if (m->type == MT_GMPC) {
        memcpy(dst, m->gmnodes, (size_t)m->steps * 48); memcpy(dst + m->steps * 12, m->gmu0, 48);
        return (int64_t)m->steps * 12 + 12;
    }
#endif
#ifdef XK_EMAP
    if (m->type == MT_EMAP) {
        const int64_t nn = (int64_t)m->emn * m->emn;
        emap_state(m->em, dst, dst + nn);
        memcpy(dst + 2 * nn, &m->emcx, 8); memcpy(dst + 2 * nn + 2, &m->emcy, 8);
        dst[2 * nn + 4] = (float)m->emnpts;
        return 2 * nn + 5;
    }
#endif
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
    if (s->f32) memcpy(s->buf, in, (size_t)s->win_n * 4);  /* k3-rocky: fp32 wire, bit exact (no scale) */
    else xws_h2f(in, s->buf, s->win_n);
    if (s->f32) return;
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
typedef struct { int e, ep; int64_t st, en, wst, wen; int16_t status; const xw_table *T; float *out; int outn; } pv_rec;
static __thread int64_t t_pv_wst;           /* k3-rocky: wall clock at the entry's gate pass (K3MMTRACE wst / wen) */
static int64_t g_pv_w0;                     /* wall clock of the first window's grant */
/* k3-rocky: a wire model's output is copied when its entry completes (the next job of the model may start, and
 * overwrite the model's buffers, before the window's reply is built) */
static int g_pv_wire_of[MM_MAXM], g_pv_wire_ready;
static pv_rec *g_pv_rec;
static int g_pv_nrec, g_pv_caprec;

static void pv_partitions(xw_table **tabs, int ntab)
{
    int par[XW_MAXH];
    for (int h = 0; h < XW_MAXH; h++) par[h] = h;
    #define PV_FIND(x) ({ int _r = (x); while (par[_r] != _r) _r = par[_r]; _r; })
    for (int t = 0; t < ntab; t++) {
        const xw_table_desc *D = tabs[t]->d;
        for (int e = 0; e < D->nent; e++)
            for (int c = 1; c < D->ent[e].ncpu; c++) {
                const int a = PV_FIND(D->ent[e].cpus[0]), b = PV_FIND(D->ent[e].cpus[c]);
                if (a != b) par[b] = a;
            }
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
    for (int t = 0; t < ntab; t++)
        for (int e = 0; e < tabs[t]->d->nent; e++) used[g_pv_hart_part[tabs[t]->d->ent[e].cpus[0]]] = 1;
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
            t_pv_wst = xw_os_now_ns();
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
    float *out = NULL;
    int outn = 0;
    if (g_pv_wire_ready && status == 0) {
        const int mi = T->e[e].model, w = g_pv_wire_of[mi];
        if (w >= 0) { out = malloc(sizeof(float) * (size_t)g_sv[w].wout_n); outn = (int)sv_out(mi, out); }
    }
    pthread_mutex_lock(&g_pv_mu);
    if (t_pv_counted) { g_pv_running[q]--; t_pv_counted = 0; }
    if (g_pv_nrec == g_pv_caprec) {
        g_pv_caprec = g_pv_caprec ? 2 * g_pv_caprec : 1024;
        g_pv_rec = realloc(g_pv_rec, sizeof(pv_rec) * (size_t)g_pv_caprec);
    }
    g_pv_rec[g_pv_nrec++] = (pv_rec){e, ep, st, en, t_pv_wst - g_pv_w0, xw_os_now_ns() - g_pv_w0, (int16_t)status, T, out, outn};
    if (g_pv_running[q] == g_pv_blocked[q]) pthread_cond_broadcast(&g_pv_cv);
    pthread_mutex_unlock(&g_pv_mu);
}

typedef struct { int w, g, cnt, status, mi; int64_t st, en; const xw_table *T; float *out[8]; int outn[8]; } pv_job;
static xw_table **g_pv_tabs;                /* the served tables (one, or the mode tables of a mode run) */
static int g_pv_ntab, g_pv_modes;
static int64_t g_pv_wgranted = INT64_MIN;   /* end of the last granted window (virtual ns); none yet */

/* k3-rocky: a live-input job (run_gmpc / run_emap on a wire) whose partition's virtual time is past the last granted
 * window waits, counted as blocked so that window can end, until the window holding it is granted (inputs staged) */
static void pv_input_wait(void)
{
    pthread_mutex_lock(&g_pv_mu);
    const int q = t_pv_part;
    if (pv_now_locked(q) >= g_pv_wgranted) {
        g_pv_blocked[q]++;
        pthread_cond_broadcast(&g_pv_cv);
        while (!g_pv_end && !xw_stopping() && pv_now_locked(q) >= g_pv_wgranted) pv_timedwait(2000000);
        g_pv_blocked[q]--;
    }
    pthread_mutex_unlock(&g_pv_mu);
}

/* k3-rocky: the mode latch of a virtual-time mode run waits until a window ending past at_v was granted (the host's
 * mode request of that window is applied before the grant) */
static void hk_pv_latch_wait(void *c, int64_t at_v)
{
    (void)c;
    pthread_mutex_lock(&g_pv_mu);
    while (!g_pv_end && !xw_stopping() && g_pv_wgranted <= at_v) pv_timedwait(2000000);
    pthread_mutex_unlock(&g_pv_mu);
}

static int pv_tab_index(const xw_table *T)
{
    for (int t = 0; t < g_pv_ntab; t++) if (g_pv_tabs[t] == T) return t;
    return 0;
}

static void hk_pv_drive(void *c, int t_in, xw_table *T_in)
{
    (void)c; (void)t_in; (void)T_in;
    const int64_t W = (int64_t)(g_pv_win_ms * 1e6);
    const int NT = g_pv_ntab;
    int *jlast[64], *jfirst[64];
    int64_t *jst[64];
    for (int t = 0; t < NT; t++) {
        const xw_table_desc *D = g_pv_tabs[t]->d;
        jlast[t] = malloc(sizeof(int) * (size_t)(D->njobs + 1)); jfirst[t] = malloc(sizeof(int) * (size_t)(D->njobs + 1));
        jst[t] = calloc((size_t)D->njobs + 1, sizeof(int64_t));
        for (int j = 0; j <= D->njobs; j++) jlast[t][j] = jfirst[t][j] = -1;
        for (int e = 0; e < D->nent; e++) {
            const int j = D->ent[e].job;
            if (jlast[t][j] < 0 || D->ent[e].group > D->ent[jlast[t][j]].group) jlast[t][j] = e;
            if (jfirst[t][j] < 0 || D->ent[e].group < D->ent[jfirst[t][j]].group) jfirst[t][j] = e;
        }
    }
    int wire_of[MM_MAXM];
    for (int i = 0; i < MM_MAXM; i++) wire_of[i] = -1;
    for (int k = 0; k < g_nsv; k++)
        for (int i = 0; i < g_sv[k].nm; i++) wire_of[g_sv[k].mi[i]] = k;
    memcpy(g_pv_wire_of, wire_of, sizeof wire_of);
    g_pv_wire_ready = 1;
    for (int k = 0; k < g_nsv; k++) xws_model_line(k, g_sv[k].name, g_sv[k].nin, g_sv[k].in, g_sv[k].nout, g_sv[k].out);
    for (int k = 0; k < g_nsv; k++) {                   /* each wire model's period: its first model's node, any table */
        double per = 0;
        int ninst = 0;
        for (int t = 0; t < NT && per <= 0; t++) {
            const xw_table_desc *D = g_pv_tabs[t]->d;
            for (int nd = 0; nd < D->nnodes; nd++)
                for (int i = 0; i < g_sv[k].nm; i++)
                    if (per <= 0 && g_pv_tabs[t]->node_model[nd] == g_sv[k].mi[i]) {
                        per = D->nodes[nd].period_ms; ninst = (int)(D->hyper_ms / per + 0.5);
                    }
        }
        if (per <= 0) xws_die("serve: a wire model has no node in the tables:", g_sv[k].name);
        char l[200];
        const int n = snprintf(l, sizeof l, "NODE %d %.3f %d%s\n", k, per, ninst, g_sv[k].f32 ? " f32" : "");
        xws_wr(l, (size_t)n);
    }
    if (g_pv_modes) {                                    /* the mode tables: TABLE t hyper_ms */
        for (int t = 0; t < NT; t++) {
            char l[200];
            const int n = snprintf(l, sizeof l, "TABLE %d %.3f\n", t, g_pv_tabs[t]->d->hyper_ms);
            xws_wr(l, (size_t)n);
        }
    }
    if (g_pv_modes) {                                    /* k3-rocky: the models of non-wire nodes (load records) */
        for (int t = 0; t < NT; t++)
            for (int nd = 0; nd < g_pv_tabs[t]->d->nnodes; nd++) {
                const int mi = g_pv_tabs[t]->node_model[nd];
                int seen = wire_of[mi] >= 0;
                for (int t2 = 0; t2 <= t && !seen; t2++)
                    for (int n2 = 0; n2 < (t2 < t ? g_pv_tabs[t2]->d->nnodes : nd); n2++)
                        if (g_pv_tabs[t2]->node_model[n2] == mi) seen = 1;
                if (seen) continue;
                char l[200];
                const int n = snprintf(l, sizeof l, "LMODEL %d %s\n", mi, g_models[mi].name);
                xws_wr(l, (size_t)n);
            }
    }
    xws_wr("READY\n", 6);
    pv_job *pj = NULL;
    struct { uint32_t mi, status; double st, en; } *lj = NULL;   /* mode run: this window's non-wire job completions */
    int nlj = 0, caplj = 0;
    int npj = 0, cappj = 0;
    pv_rec *recs = NULL;
    int caprecs = 0;
    long wcount[16] = {0};                              /* mode run: per wire model, its jobs so far (the instance id) */
    for (;;) {
        uint32_t h[4];
        if (!xws_rd(h, 16)) break;
        if (h[0] != PV_MAGIC) { fprintf(stderr, "k3mm serve: bad window magic\n"); break; }
        const uint32_t k = h[1];
        for (uint32_t q = 0; q < h[2]; q++) {           /* stage the released jobs' inputs (no entry runs now) */
            uint32_t jg[2];
            if (!xws_rd(jg, 8) || jg[0] >= (uint32_t)g_nsv) goto end;
            sv_wire *s = &g_sv[jg[0]];
            const size_t es = s->f32 ? 4 : 2;
            uint16_t *in = malloc((size_t)s->win_n * es);
            if (!xws_rd(in, (size_t)s->win_n * es)) { free(in); goto end; }
            sv_wire_in(s, in);
            for (int i = 0; i < s->nm; i++) sv_stage(s->mi[i], s->buf, s->win_n);
            free(in);
        }
        if (!g_pv_modes && (int64_t)(k + 1) * W > (int64_t)g_pv_tabs[0]->d->epochs * g_pv_tabs[0]->H) {
            fprintf(stderr, "k3mm serve: table epochs exhausted\n"); break;
        }
        if (g_pv_modes && h[3]) xw_mode_request((int)h[3] - 1, 0);   /* k3-rocky: the host's mode (+1; 0 = keep) */
        pthread_mutex_lock(&g_pv_mu);                    /* grant the window to every partition */
        g_pv_wend = (int64_t)(k + 1) * W;
        g_pv_wgranted = g_pv_wend;
        const int64_t wnow = xw_os_now_ns();
        if (!g_pv_w0) g_pv_w0 = wnow;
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
            pv_rec *x = &recs[r];
            const xw_table *T = x->T;
            const int ti = pv_tab_index(T);
            const xw_table_desc *D = T->d;
            const xw_entry_desc *ed = &D->ent[x->e];
            if (x->status == 0 || x->status == 2) {
                char cl[256];
                int n = 0;
                for (int cc = 0; cc < ed->ncpu; cc++) n += snprintf(cl + n, sizeof cl - n, "%s%d", cc ? "," : "", ed->cpus[cc]);
                fprintf(stderr, "K3MMTRACE win=%u ep=%d node=%s group=%d st_ms=%.3f en_ms=%.3f cpus=%s tab=%d entry=%d status=%d wst_ms=%.3f wen_ms=%.3f\n", k,
                        x->ep, D->nodes[ed->node].name, ed->group, x->st / 1e6, x->en / 1e6, cl, ti, x->e, x->status,
                        x->wst / 1e6, x->wen / 1e6);
            }
            if (x->e == jfirst[ti][ed->job]) jst[ti][ed->job] = x->st;
            if (x->e != jlast[ti][ed->job]) { free(x->out); continue; }
            const int mi = T->e[x->e].model, w = wire_of[mi];
            if (w < 0 && g_pv_modes) {
                if (nlj == caplj) { caplj = caplj ? 2 * caplj : 16; lj = realloc(lj, sizeof *lj * (size_t)caplj); }
                lj[nlj].mi = (uint32_t)mi; lj[nlj].status = (uint32_t)x->status;
                lj[nlj].st = jst[ti][ed->job] / 1e6; lj[nlj].en = x->en / 1e6; nlj++;
            }
            if (w < 0) { free(x->out); continue; }
            int g;
            if (g_pv_modes || g_sv[w].any) g = (int)wcount[w]++;      /* per wire model, in completion order */
            else g = x->ep * (int)(D->hyper_ms / D->nodes[ed->node].period_ms + 0.5) + ed->inst;
            int f = -1;
            if (!g_sv[w].any)
                for (int i = 0; i < npj; i++)
                    if (pj[i].w == w && pj[i].g == g) f = i;
            if (f < 0) {
                if (npj == cappj) { cappj = cappj ? 2 * cappj : 64; pj = realloc(pj, sizeof(pv_job) * (size_t)cappj); }
                pj[npj] = (pv_job){w, g, 0, 0, mi, INT64_MAX, 0, T, {0}, {0}};
                f = npj++;
            }
            pv_job *p = &pj[f];
            for (int i = 0; i < g_sv[w].nm; i++)          /* this model's output, as it completed */
                if (g_sv[w].mi[i] == mi) { free(p->out[i]); p->out[i] = x->out; p->outn[i] = x->outn; x->out = NULL; }
            free(x->out);
            p->mi = mi;
            p->cnt++;
            if (x->status) p->status = x->status;
            if (jst[ti][ed->job] < p->st) p->st = jst[ti][ed->job];
            if (x->en > p->en) p->en = x->en;
            if (p->cnt == (g_sv[w].any ? 1 : g_sv[w].nm)) ndone++;
        }
        const uint32_t hr[4] = {PV_MAGIC, k, (uint32_t)ndone, (uint32_t)nlj};   /* h[3]: load records after the wire jobs */
        xws_wr(hr, 16);
        for (int i = 0; i < npj;) {                      /* reply with every wire job completed in this window */
            pv_job *p = &pj[i];
            sv_wire *s = &g_sv[p->w];
            if (p->cnt < (s->any ? 1 : s->nm)) { i++; continue; }
            int64_t o = 0;
            for (int m = 0; m < s->nm; m++) {
                if (s->any && s->mi[m] != p->mi) continue;
                if (p->out[m]) { memcpy(s->buf + o, p->out[m], sizeof(float) * (size_t)p->outn[m]); o += p->outn[m]; }
                else o += sv_out(s->mi[m], s->buf + o);
                free(p->out[m]); p->out[m] = NULL;
            }
            const uint32_t jh[4] = {(uint32_t)p->w, (uint32_t)p->g, (uint32_t)p->status, (uint32_t)(s->any ? p->mi : 0)};
            const double tt[2] = {p->st / 1e6, p->en / 1e6};
            xws_wr(jh, 16);
            xws_wr(tt, 16);
            if (s->f32) xws_wr(s->buf, (size_t)s->wout_n * 4);
            else { xws_f2h(s->buf, s->wout, s->wout_n); xws_wr(s->wout, (size_t)s->wout_n * 2); }
            fprintf(stderr, "K3MMREQ win=%u model=%s inst=%d status=%d t_start_ms=%.3f t_end_ms=%.3f by=%s\n", k, s->name, p->g,
                    p->status, tt[0], tt[1], g_models[p->mi].name);
            pj[i] = pj[--npj];
        }
        for (int i = 0; i < nlj; i++) xws_wr(&lj[i], 24);   /* u32 model, u32 status, f64 start ms, f64 end ms */
        nlj = 0;
    }
end:
    pthread_mutex_lock(&g_pv_mu);
    g_pv_end = 1;
    pthread_cond_broadcast(&g_pv_cv);
    pthread_mutex_unlock(&g_pv_mu);
    for (int t = 0; t < NT; t++) { free(jlast[t]); free(jfirst[t]); free(jst[t]); }
    free(pj); free(recs); free(lj);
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
    if (&xw_nunits_fn) xw_nunits_fn = su_nunits_model;   /* (suite-ports) table U1 -1 */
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
    cfg.shed = atoi(mbpi_argval(argc, argv, "--shed", vq ? "1" : "0"));   /* Q566: on by default on the VENTUNO Q */
    cfg.defer = atoi(mbpi_argval(argc, argv, "--defer", vq ? "1" : "0"));  /* Q576: on by default on the VENTUNO Q (DESIGN.md "Deferral") */
    cfg.event_nodes = mbpi_argval(argc, argv, "--event", NULL);           /* DESIGN.md "Events" (+ models-file `event NAME`, asr models) */
    cfg.event_deadline_ns = (int64_t)(atof(mbpi_argval(argc, argv, "--event-deadline-ms", "5000")) * 1e6);
    cfg.shed_classes = mbpi_argval(argc, argv, "--shed-class", NULL);
#ifdef XK_HTP
    g_fb_cpu = atoi(mbpi_argval(argc, argv, "--htp-fb-cpu", "-1"));
    g_htp_ewake = atoi(mbpi_argval(argc, argv, "--htp-ewake", "1"));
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
            if (!strncmp(line, "event ", 6)) {         /* events: event NAME ... (table node or model names; DESIGN.md "Events") */
                char *sv = NULL;
                for (char *t = strtok_r(line + 6, " \t\n", &sv); t; t = strtok_r(NULL, " \t\n", &sv)) {
                    if (g_nevent == MM_MAXM) die("too many event names", mf);
                    snprintf(g_event_name[g_nevent++], sizeof g_event_name[0], "%s", t);
                    printf("MMEVENT %s\n", t);
                }
                continue;
            }
            if (!strncmp(line, "shed ", 5)) {          /* Q566: shed NAME CLASS (0 protected, >= 1 sheddable, higher first) */
                char nm[32];
                int cls;
                if (sscanf(line, "shed %31s %d", nm, &cls) != 2 || cls < 0 || g_nshed == MM_MAXM) die("bad shed line", mf);
                snprintf(g_shed_name[g_nshed], sizeof g_shed_name[0], "%s", nm);
                g_shed_cls[g_nshed++] = cls;
                printf("MMSHED %s class=%d\n", nm, cls);
                continue;
            }
            if (!strncmp(line, "env ", 4)) {           /* vq-devices: env K=V ... (V empty: unset) for the next models */
                char *sv = NULL;
                for (char *t = strtok_r(line + 4, " \t\n", &sv); t; t = strtok_r(NULL, " \t\n", &sv)) {
                    char *eq = strchr(t, '=');
                    if (!eq || eq == t) die("bad env line", mf);
                    *eq = 0;
                    if (eq[1]) setenv(t, eq + 1, 1);
                    else unsetenv(t);
#ifdef XK_HTP
                    if (!strcmp(t, "HTP_F16HMX") && &htp_f16hmx) htp_f16hmx = -1;   /* the htp kind caches it: re-read */
#endif
                    printf("MMENV %s=%s\n", t, eq + 1);
                }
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
        .table_report = ex_table_report, .team_prewake_ns = ex_team_prewake_ns, .team_prewake = ex_team_prewake,
        .shed_class = ex_shed_class,
        .is_event = ex_is_event,
        .event_failed = ex_event_failed,
#ifdef XK_HTP
        .release_wait = ex_release_wait,
#endif
    };
    /* vq-integ mode run: --mode-epochs E [--mode-warm W] [--mode0 M] [--mode-seq M:N,M:N,...] [--mode-latch-us 2000]:
     * the --tables are mode tables 0..T-1 run as one sequence of E epochs (xw.h, xw_config.mode_epochs); --mode-seq
     * scripts the mode of each epoch (M:N = mode M for N epochs, M = -1: the latest request, i.e. a vad onset_mode or
     * hold); the rest of the epochs hold. --mode-prewarm-us U (default 0 = off): on a request that switches mode, flush a
     * GPU warm kernel of U us and send the NPU an early wakeup of U us if the new mode's table uses those kinds. */
    static int mseq[1 << 16];
    cfg.mode_epochs = atoi(mbpi_argval(argc, argv, "--mode-epochs", "0"));
    if (cfg.mode_epochs > (1 << 16)) { fprintf(stderr, "k3mm: --mode-epochs <= 65536\n"); return 2; }
    cfg.mode_warm = atoi(mbpi_argval(argc, argv, "--mode-warm", "1"));
    cfg.mode0 = atoi(mbpi_argval(argc, argv, "--mode0", "0"));
    cfg.mode_latch_ns = (int64_t)(atof(mbpi_argval(argc, argv, "--mode-latch-us", "2000")) * 1e3);
    g_mode_prewarm_us = atof(mbpi_argval(argc, argv, "--mode-prewarm-us", "0"));
    if (cfg.mode_epochs > 0) {
        for (int g = 0; g < cfg.mode_epochs; g++) mseq[g] = -1;
        const char *sq = mbpi_argval(argc, argv, "--mode-seq", NULL);
        int g = 0;
        for (const char *q = sq; q && *q && g < cfg.mode_epochs;) {
            int md = atoi(q), cnt = 1;
            while (*q && *q != ':' && *q != ',') q++;
            if (*q == ':') { cnt = atoi(++q); while (*q && *q != ',') q++; }
            if (*q == ',') q++;
            for (int k = 0; k < cnt && g < cfg.mode_epochs; k++) mseq[g++] = md;
        }
        cfg.mode_seq = sq ? mseq : NULL;
        ex.mode_prewarm = ex_mode_prewarm;
    }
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
    for (int t = 0; t < ntab && t < 64; t++) {     /* vq-integ: devices each mode table uses (mode_prewarm) */
        const xw_table_desc *d = tabs[t]->d;
        for (int e = 0; e < d->nent; e++) {
            const int k = g_pf.kind[d->ent[e].cpus[0]];
            if (k == KIND_GPU || g_models[tabs[t]->e[e].model].gmsplit) g_mode_kinds[t] |= 1;   /* vq-integ2: split = GPU too */
            if (k == KIND_HTP) g_mode_kinds[t] |= 2;
        }
    }
    /* the lane boost stays below the watchdog main thread (fifo + 10) */
    cfg.lane_boost = atoi(mbpi_argval(argc, argv, "--lane-boost", "1"));
    if (cfg.lane_boost < 1 || cfg.lane_boost > 9) { fprintf(stderr, "k3mm: --lane-boost must be 1-9\n"); return 2; }
    g_kinds = mbpi_argval(argc, argv, "--kinds", "");
    xw_hooks hk = {.ctx = NULL, .adjust_used = hk_adjust_used, .window = hk_window, .table_done = hk_table_done};
    if (g_serve) {
        const int modes = g_pv && cfg.mode_epochs > 0;   /* k3-rocky: the mode tables of a mode run, served periodically */
        if (!modes && (ntab != 1 || (g_pv ? tabs[0]->d->hyper_ms <= 0 : tabs[0]->d->hyper_ms != 0))) {
            fprintf(stderr, "k3mm serve: one table, hyper_ms 0 (--serve) or > 0 (--serve-periodic), or mode tables with --mode-epochs\n");
            return 2;
        }
        g_pv_tabs = tabs; g_pv_ntab = modes ? ntab : 1; g_pv_modes = modes;
        serve_load(serve_spec);
        g_sv_st = calloc((size_t)tabs[0]->d->nent, sizeof(int64_t));
        g_sv_en = calloc((size_t)tabs[0]->d->nent, sizeof(int64_t));
        g_sv_stat = calloc((size_t)tabs[0]->d->nent, sizeof(int16_t));
        if (g_pv) {
            pv_partitions(tabs, g_pv_ntab);
            if (modes) hk.latch_wait = hk_pv_latch_wait;
            g_live_wait = pv_input_wait;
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
    g_power = atoi(mbpi_argval(argc, argv, "--power", "0"));
    if (g_power && !pwr_find()) { fprintf(stderr, "k3mm: --power: no ina232 hwmon\n"); g_power = 0; }
    if (g_power) {              /* idle: models loaded (accelerator votes held), no work */
        pwr_start();
        usleep((useconds_t)(atof(mbpi_argval(argc, argv, "--power-idle-s", "2")) * 1e6));
        g_pwr_idle_w = pwr_stop();
    }
    const int rc = xw_run(tabs, ntab, &ex, &g_pf, &cfg, &hk);
    printf("EVENTFAIL commands_failed=%d\n", atomic_load(&g_event_fails));
#ifdef XK_SPEECH
    for (int i = 0; i < g_nmodels; i++)         /* whisper-npu: per asrn model, mel windows / encoder outputs / stale decodes */
        if (g_models[i].type == MT_ASR && g_models[i].spx)
            printf("ASRNPU %s mel=%ld enc=%ld stale_decodes=%ld last_mel_ms=%.2f text=|%s|\n", g_models[i].name, g_models[i].spmel,
                   g_models[i].spenc, g_models[i].spstale, xs_asr_mel_ms(g_models[i].sp), xs_asr_text(g_models[i].sp));
#endif
    if (rc) return rc;
    if (g_power) {              /* the measured window of the last gated table */
        const double Hs = tabs[ntab - 1]->d->hyper_ms / 1e3;
        printf("POWER idle_W=%.3f window_W=%.3f above_idle_W=%.3f samples=%ld energy_mJ_per_hyper=%.1f above_idle_mJ_per_hyper=%.1f\n",
               g_pwr_idle_w, g_pwr_win_w, g_pwr_win_w - g_pwr_idle_w, g_pwr_win_n, g_pwr_win_w * Hs * 1e3,
               (g_pwr_win_w - g_pwr_idle_w) * Hs * 1e3);
    }
#ifdef XK_CG
    for (int i = 0; i < g_nmodels; i++) if (g_models[i].type == MT_CG) { xw_cg_lib_verify(); break; }
#endif
    if (mbpi_argval(argc, argv, "--dump", NULL)) {    /* the output of each model's last completed job */
        for (int i = 0; i < g_nmodels; i++) {
            mm_model *m = &g_models[i];
            if (m->type == MT_SYNTH) continue;
            char p[600];
            snprintf(p, sizeof p, "%s.%s.out", mbpi_argval(argc, argv, "--dump", NULL), m->name);
            FILE *f = fopen(p, "wb");
            if (!f) continue;
            if (m->type == MT_DDPM || m->type == MT_QDDPM || m->type == MT_HDDPM || m->type == MT_GDDPM) fwrite(m->x, 4, m->n, f);
            else if (m->type == MT_HCHUNK) fwrite(m->x, 1, m->noise, f);
            else if (m->type == MT_GMPC || m->type == MT_EMAP || m->type == MT_VAD || m->type == MT_ASR)
                dump_vq_integ(m, f, mbpi_argval(argc, argv, "--dump", NULL));
#ifdef XK_CG
            else if (m->type == MT_CG) xw_cg_lib_dump(m->cgi, f);
#endif
#ifdef XK_SU
            else if (m->type == MT_SU) { su_dump(m->su, f); printf("SUHASH %s %08x\n", m->name, su_hash(m->su)); }
#endif
#ifdef XK_QNN
            else if (m->type == MT_QRUN || m->type == MT_QSEQ) {
                xk_qnn_graph *q = m->qg[m->nq - 1];
                for (int o = 0; o < xk_qnn_nio(q, 1); o++) fwrite(xk_qnn_buf(q, 1, o), 1, xk_qnn_io_bytes(q, 1, o), f);
            }
#endif
            else if (m->type == MT_CHUNK) fwrite(m->x, 1, m->noise, f);
#ifdef XK_LLM
            else if (m->type == MT_LLM) { int32_t ut = m->llm->utt; fwrite(&ut, 4, 1, f); fwrite(m->llm->gen, 4, (size_t)m->llm->ncalls, f); }
#endif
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
    if (g_xl_n)          /* vq-offload: cross-kind hand-offs (all epochs, incl. warm-up) */
        printf("XLINK handoffs=%ld bytes_per=%.0f ms_per=%.4f\n", g_xl_n, g_xl_bytes / g_xl_n, g_xl_ns / g_xl_n / 1e6);
#ifdef XK_HTP
    if (g_htp_inited) {   /* NPU busy over the measured window of the last table: DSP-side range spans, host mutex time */
        const double wall = (g_win_t[1] - g_win_t[0]) / 1e6;
        const double dsp = (double)(g_win_dsp[1] - g_win_dsp[0]) / 19200.0, held = (g_win_held[1] - g_win_held[0]) / 1e6;
        printf("HTPBUSY window_ms=%.1f dsp_ms=%.1f dsp_frac=%.4f held_ms=%.1f held_frac=%.4f ranges=%llu ewake_sent=%ld ewake_late=%ld\n",
               wall, dsp, wall > 0 ? dsp / wall : 0, held, wall > 0 ? held / wall : 0, (unsigned long long)g_htp_ranges,
               g_ewake_sent, g_ewake_late);
        for (int i = 0; i < g_nmodels; i++) if (g_models[i].type == MT_HDDPM) htp_hoist_stats((htp_graph *)g_models[i].xg);   /* vq-dlm-resident */
    }
#endif
    for (int i = 0; i < g_nmodels; i++)            /* vq-concurrent: gmpc per-plan device / launch times */
        if (g_models[i].type == MT_GMPC && g_models[i].gmn) {
            mm_model *m = &g_models[i];
            const long n = m->gmn;
            double *a = malloc(sizeof(double) * n), *b = malloc(sizeof(double) * n);
            memcpy(a, m->gmdev, sizeof(double) * n); memcpy(b, m->gmpre, sizeof(double) * n);
            qsort(a, n, 8, dcmp); qsort(b, n, 8, dcmp);
            printf("GMPCSTAT %s plans=%ld dev_med=%.3f dev_p90=%.3f dev_max=%.3f pre_med=%.3f pre_p90=%.3f pre_max=%.3f\n", m->name, n,
                   a[n / 2], a[n * 9 / 10], a[n - 1], b[n / 2], b[n * 9 / 10], b[n - 1]);
            free(a); free(b);
        }
    /* vq-integ2: close the gmpc handles when a debug / statistics line of the engine is wanted (it prints at close:
     * GMPC_FLAG_VERIFY / GMPC_SPLIT_VERIFY stale-value counts, GMPC_SPLIT_STATS per-iteration breakdown) */
#ifdef XK_GMPC
    if (getenv("GMPC_FLAG_VERIFY") || getenv("GMPC_SPLIT_VERIFY") || getenv("GMPC_SPLIT_STATS"))
        for (int i = 0; i < g_nmodels; i++)
            if (g_models[i].type == MT_GMPC && g_models[i].gm) {
                printf("GMPCCLOSE %s plans=%llu\n", g_models[i].name, (unsigned long long)g_models[i].nexec);
                fflush(stdout);
                gmpc_close(g_models[i].gm);
                g_models[i].gm = NULL;
            }
#endif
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
