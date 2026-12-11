/* gmpc_rt.c: OpenCL backend of gmpc (Adreno 623). One context + in-order profiling queue per handle. The program is
 * built per configuration: static parameters become literals (-DPRMV_<i>), per-plan ones (GP_DYN_LIST) are read from a
 * small __constant buffer. Per plan: one write of the dynamic block (parameters, state, nodes, patch), k_maps (FULL),
 * Ndiffuse x (rollout, update), one read; one host wait.
 * Outputs: the last update writes nodes, reward info and a sequence flag into a persistently mapped host-visible buffer
 * (CL_MEM_ALLOC_HOST_PTR; the rollout's mean-sample trajectory likewise): no read commands after the last kernel.
 * Wait (cfg wait_mode): 0 clFinish, 1 flush + spin on the last kernel's event, 3 poll the flag (2 s timeout -> clFinish).
 * Env: GMPC_PERF=high|normal|low (cl_qcom_perf_hint), GMPC_WG (rollout work-group, default 128 FULL / 64 SRBD),
 * GMPC_CH (samples per update group, default 256), GMPC_OPTS (extra build options), GMPC_DUMPSRC=file,
 * GMPC_STRICT=1 (no -cl-fast-relaxed-math; the default fast math measured at the fp32 floor, REPORT.md). */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "gmpc_int.h"
#include "gmpc_idx.h"
#include "gmpc_model_h.h"      /* static const char gmpc_model_h_src[] (generated) */
#include "gmpc_idx_h.h"
#include "go1_params_h.h"
#include "gmpc_cl.h"
#include "gmpc_gen_h.h"     /* generated straight-line model blocks (tools/gen/trace.cc) */

typedef struct {
    cl_platform_id p; cl_device_id d; cl_context ctx; cl_command_queue q; cl_program pr;
    cl_kernel kroll, kupd, kmaps;
    cl_mem Pb, x0, patch, img, imgb, Yb[2], Bm, sig, Ys, rew, traj, part, cnt, hout, con, pf;
    float *hp, *tp;                     /* persistently mapped host-visible outputs (hout: nodes | info | flag; traj) */
    int seq; long nflag_fallback, nslept;
    double wspin_ms;            /* vq-integ2: split flag poll: spin budget before 20 us sleeps (< 0: spin only) */
    int prof; double pt[3]; long pn;
    int ilp2;     /* GMPC_PROF=1: summed kernel times (maps, rollouts, updates) and plans */
    size_t groll, lroll, gupd, lupd, gmaps;
    int wg, uwg, ch, nchunk, wait;
    double build_ms;
    /* idle-opt split mode (gmpc_split.c): rollouts of samples [0, ng) per call, rewards / samples / flag host-visible */
    int split, sseq, ywrite, verify, vng, vprint, swait, fverify;
    cl_event slast;
    long vbad, vn;
    cl_mem sfl;
    volatile int *sfp;
    float *rewp, *Ysp;
    float ybs[2][(GMPC_MAXHN + 1) * 12], sP[GMPC_NP];
} gpu;
#define CK(e, what) do { cl_int _e = (e); if (_e) { fprintf(stderr, "gmpc: %s: OpenCL error %d\n", what, _e); return -1; } } while (0)
#define CKN(e, what) do { cl_int _e = (e); if (_e) { fprintf(stderr, "gmpc: %s: OpenCL error %d\n", what, _e); goto fail; } } while (0)

static cl_mem mk(gpu *G, size_t bytes, cl_int *e) { return clCreateBuffer(G->ctx, CL_MEM_READ_WRITE, bytes ? bytes : 4, NULL, e); }

static int dyn(const float *P, int i)
{
    static const int D[] = GP_DYN_LIST, DG[] = GP_GAIT_DYN_LIST;
    for (unsigned k = 0; k < sizeof D / sizeof D[0]; k++) if (D[k] == i) return 1;
    if (P[GP_GAITDYN] > 0) for (unsigned k = 0; k < sizeof DG / sizeof DG[0]; k++) if (DG[k] == i) return 1;
    return 0;
}

static int gpu_plan(struct gmpc *g, const gmpc_input *in, gmpc_output *out)
{
    gpu *G = (gpu *)g->impl;
    double t0 = gmpc_now_ms();
    int full = g->c.model == GMPC_FULL, H = g->H, K = g->HN + 1, nd = in->ndiffuse ? in->ndiffuse : g->c.ndiffuse;
    int ns = full ? 37 : 13;
    float P[GMPC_NP];
    memcpy(P, g->P, sizeof P);
    P[GP_CX] = in->cx; P[GP_CY] = in->cy; P[GP_VX] = in->vx; P[GP_WZ] = in->wz; P[GP_SVY] = in->vy;
    P[GP_HC] = cosf(in->heading); P[GP_HS] = sinf(in->heading); P[GP_T0] = in->t0; P[GP_SZREF] = in->zref;
    cl_event ew = NULL;
    CK(clEnqueueWriteBuffer(G->q, G->Pb, CL_FALSE, 0, sizeof P, P, 0, NULL, &ew), "write P");
    CK(clEnqueueWriteBuffer(G->q, G->x0, CL_FALSE, 0, ns * 4, in->state, 0, NULL, NULL), "write x0");
    CK(clEnqueueWriteBuffer(G->q, G->Yb[0], CL_FALSE, 0, K * 48, out->nodes, 0, NULL, NULL), "write nodes");
    cl_event e0 = NULL, e1 = NULL;
    cl_event evk[2 * GMPC_MAXND + 2]; int evt[2 * GMPC_MAXND + 2], nev = 0;
    if (full) {
        CK(clEnqueueWriteBuffer(G->q, G->patch, CL_FALSE, 0, (size_t)g->c.map_n * g->c.map_n * 4, in->patch, 0, NULL, NULL), "write patch");
        CK(clEnqueueNDRangeKernel(G->q, G->kmaps, 1, NULL, &G->gmaps, NULL, 0, NULL, &e0), "k_maps");
        if (G->prof) evk[nev] = e0, evt[nev++] = 0;
    } else {
        CK(clEnqueueWriteBuffer(G->q, G->con, CL_FALSE, 0, (size_t)H * 16, in->contact, 0, NULL, NULL), "write con");
        CK(clEnqueueWriteBuffer(G->q, G->pf, CL_FALSE, 0, (size_t)H * 48, in->feet, 0, NULL, NULL), "write feet");
    }
    unsigned seed = in->seed;
    int narg = 10, NK = K * 12;

    int seqv = ++G->seq;
    for (int i = 0; i < nd; i++) {
        cl_mem yi = G->Yb[i & 1], yo = i == nd - 1 ? G->hout : G->Yb[(i + 1) & 1];
        CK(clSetKernelArg(G->kroll, full ? 4 : 2, sizeof(cl_mem), &yi), "arg");
        CK(clSetKernelArg(G->kroll, narg, sizeof seed, &seed), "arg");
        CK(clSetKernelArg(G->kroll, narg + 1, sizeof i, &i), "arg");
        cl_event er = NULL;
        CK(clEnqueueNDRangeKernel(G->q, G->kroll, 1, NULL, &G->groll, &G->lroll, 0, NULL, (!full && i == 0) ? &e0 : (G->prof ? &er : NULL)), "roll");
        if (G->prof) evk[nev] = (!full && i == 0) ? e0 : er, evt[nev++] = 1;
        CK(clSetKernelArg(G->kupd, 3, sizeof(cl_mem), &yo), "arg");
        CK(clSetKernelArg(G->kupd, 4, sizeof seqv, &seqv), "arg");
        cl_event eu = NULL;
        CK(clEnqueueNDRangeKernel(G->q, G->kupd, 1, NULL, &G->gupd, &G->lupd, 0, NULL, i == nd - 1 ? &e1 : (G->prof ? &eu : NULL)), "upd");
        if (G->prof) evk[nev] = i == nd - 1 ? e1 : eu, evt[nev++] = 2;
    }
    out->t_enq_ms = gmpc_now_ms() - t0;
    volatile int *flag = (volatile int *)(G->hp + NK + 3);
    if (G->wait == 3) {                 /* poll the flag the last update writes into host-visible memory */
        clFlush(G->q);
        double tl = gmpc_now_ms() + 2000;
        while (*flag != seqv) if (gmpc_now_ms() > tl) { G->nflag_fallback++; clFinish(G->q); break; }
    } else if (G->wait == 1) {          /* flush + spin on the last event */
        clFlush(G->q);
        cl_int st = CL_QUEUED;
        while (st != CL_COMPLETE) clGetEventInfo(e1, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof st, &st, NULL);
    } else clFinish(G->q);
    memcpy(out->nodes, G->hp, NK * 4);
    float info[3] = {G->hp[NK], G->hp[NK + 1], G->hp[NK + 2]};
    if (G->fverify) {     /* idle-opt GMPC_FLAG_VERIFY=1 (debug): nodes / info seen at the flag vs an explicit read after clFinish */
        float b[(GMPC_MAXHN + 1) * 12 + 3];
        clFinish(G->q);
        clEnqueueReadBuffer(G->q, G->hout, CL_TRUE, 0, (NK + 3) * 4, b, 0, NULL, NULL);
        long bad = 0;
        for (int i = 0; i < NK; i++) bad += memcmp(out->nodes + i, b + i, 4) != 0;
        for (int i = 0; i < 3; i++) bad += memcmp(info + i, b + NK + i, 4) != 0;
        G->vbad += bad; G->vn += NK + 3;
        if (bad && G->vprint++ < 5) fprintf(stderr, "gmpc: flag verify: %ld of %d values differ at the flag (seq %d)\n", bad, NK + 3, seqv);
    }
    if (out->traj) memcpy(out->traj, G->tp, (size_t)H * ns * 4);
    out->t_wall_ms = gmpc_now_ms() - t0;
    clWaitForEvents(1, &e1);
    if (G->prof) {
        for (int i = 0; i < nev; i++) {
            cl_ulong a = 0, b = 0;
            clGetEventProfilingInfo(evk[i], CL_PROFILING_COMMAND_START, sizeof a, &a, NULL);
            clGetEventProfilingInfo(evk[i], CL_PROFILING_COMMAND_END, sizeof b, &b, NULL);
            G->pt[evt[i]] += (b - a) * 1e-6;
            if (evk[i] != e0 && evk[i] != e1) clReleaseEvent(evk[i]);
        }
        G->pn++;
    }
    cl_ulong s = 0, en = 0, qw = 0;
    clGetEventProfilingInfo(e0, CL_PROFILING_COMMAND_START, sizeof s, &s, NULL);
    clGetEventProfilingInfo(e1, CL_PROFILING_COMMAND_END, sizeof en, &en, NULL);
    clGetEventProfilingInfo(ew, CL_PROFILING_COMMAND_QUEUED, sizeof qw, &qw, NULL);
    out->t_dev_ms = (en - s) * 1e-6;
    out->t_pre_ms = ((double)s - (double)qw) * 1e-6;
    out->t_tail_ms = out->t_wall_ms - ((double)en - (double)qw) * 1e-6;
    clReleaseEvent(e0); clReleaseEvent(e1); clReleaseEvent(ew);
    out->rew_mean = info[0]; out->rew_nominal = info[1];
    if (out->u0) {
        float u[(GMPC_MAXH + 1) * 12];
        gmpc_nodes_to_u(g, out->nodes, u);
        for (int i = 0; i < 12; i++) {
            if (full) {
                float a = fminf(fmaxf(u[i], -1), 1);
                int k = i % 3;
                float lo = g->P[GP_JLO0 + 2 * k], hi = g->P[GP_JHI0 + 2 * k];
                out->u0[i] = lo + (a + 1) * 0.5f * (hi - lo);
            } else out->u0[i] = u[i];
        }
    }
    return 0;
}

/* ---- idle-opt split mode (CPU+GPU, gmpc_split.c). Per plan: gmpc_gpu_split_begin (dynamic block, k_maps); per annealing
 * iteration: gmpc_gpu_split_iter (nodes, one rollout launch over samples [0, ng), flush) and gmpc_gpu_split_wait (poll
 * the host-visible flag the last work-group writes). Nodes: GMPC_SPLIT_YWRITE=1 (default) a non-blocking write command
 * into the iteration's node buffer, 0 a store into a persistently mapped host-visible buffer (no command). */
int gmpc_gpu_split_begin(struct gmpc *g, const gmpc_input *in)
{
    gpu *G = (gpu *)g->impl;
    float *P = G->sP;      /* kept in the handle: the non-blocking write reads it later */
    memcpy(P, g->P, sizeof G->sP);
    P[GP_CX] = in->cx; P[GP_CY] = in->cy; P[GP_VX] = in->vx; P[GP_WZ] = in->wz; P[GP_SVY] = in->vy;
    P[GP_HC] = cosf(in->heading); P[GP_HS] = sinf(in->heading); P[GP_T0] = in->t0; P[GP_SZREF] = in->zref;
    CK(clEnqueueWriteBuffer(G->q, G->Pb, CL_FALSE, 0, sizeof G->sP, P, 0, NULL, NULL), "write P");
    CK(clEnqueueWriteBuffer(G->q, G->x0, CL_FALSE, 0, 37 * 4, in->state, 0, NULL, NULL), "write x0");
    CK(clEnqueueWriteBuffer(G->q, G->patch, CL_FALSE, 0, (size_t)g->c.map_n * g->c.map_n * 4, in->patch, 0, NULL, NULL), "write patch");
    CK(clEnqueueNDRangeKernel(G->q, G->kmaps, 1, NULL, &G->gmaps, NULL, 0, NULL, NULL), "k_maps");
    return 0;
}

int gmpc_gpu_split_iter(struct gmpc *g, const float *Yb, unsigned seed, int it, int ng, void **ev)
{
    gpu *G = (gpu *)g->impl;
    int K = g->HN + 1, seqv = ++G->sseq;
    cl_mem yi = G->Yb[it & 1];
    if (G->ywrite) {
        memcpy(G->ybs[it & 1], Yb, K * 48);
        CK(clEnqueueWriteBuffer(G->q, yi, CL_FALSE, 0, K * 48, G->ybs[it & 1], 0, NULL, NULL), "write nodes");
    } else {
        yi = G->hout;      /* mapped node buffer (no k_upd in split mode) */
        memcpy(G->hp, Yb, K * 48);
    }
    size_t gs = (size_t)((4 * ng + G->wg - 1) / G->wg) * G->wg;
    G->vng = ng;
    CK(clSetKernelArg(G->kroll, 4, sizeof(cl_mem), &yi), "arg");
    CK(clSetKernelArg(G->kroll, 10, sizeof seed, &seed), "arg");
    CK(clSetKernelArg(G->kroll, 11, sizeof it, &it), "arg");
    CK(clSetKernelArg(G->kroll, 12, sizeof ng, &ng), "arg");
    CK(clSetKernelArg(G->kroll, 15, sizeof seqv, &seqv), "arg");
    CK(clEnqueueNDRangeKernel(G->q, G->kroll, 1, NULL, &gs, &G->lroll, 0, NULL, (cl_event *)ev), "roll");
    G->slast = *(cl_event *)ev;
    clFlush(G->q);
    return seqv;
}

/* poll the flag; rew / Ys: the mapped host-visible arrays (rows [0, ng) valid). 0 ok, 1 = fell back to clFinish */
long gmpc_gpu_split_nslept(struct gmpc *g) { return ((gpu *)g->impl)->nslept; }
void gmpc_gpu_split_wspin(struct gmpc *g, double ms) { ((gpu *)g->impl)->wspin_ms = ms; }
int gmpc_gpu_split_wait(struct gmpc *g, int seqv, const float **rew, const float **Ys)
{
    gpu *G = (gpu *)g->impl;
    int fb = 0;
    double tl = gmpc_now_ms() + 2000;
    /* GMPC_SPLIT_WAIT: 0 the flag only (other work-groups' lines can still be in flight: measured), 1 spin on the
     * rollout event's status, 2 the flag then the event status, 3 clFinish */
    if (G->swait == 0 || G->swait == 2)
    {   /* vq-integ2: bounded spin (GMPC_SPLIT_SPINWAIT_US, default 1000), then 20 us sleeps (the inline poller is the
         * walker's SCHED_FIFO team master: an unbounded spin can starve a kernel worker the submission needs) */
        double tw = gmpc_now_ms() + (G->wspin_ms < 0 ? 1e12 : G->wspin_ms); int kk = 0, sl = 0;   /* < 0: spin (proxy) */
        while (*G->sfp != seqv) {
            if (gmpc_now_ms() > tl) { G->nflag_fallback++; clFinish(G->q); fb = 1; break; }
            if (++kk == 64) { kk = 0; if (gmpc_now_ms() > tw) { struct timespec ts = {0, 20000}; nanosleep(&ts, NULL); sl = 1; } }
        }
        G->nslept += sl;
    }
    if (G->swait == 1 || G->swait == 2) {
        cl_int st = CL_QUEUED;
        while (st != CL_COMPLETE) clGetEventInfo(G->slast, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof st, &st, NULL);
    }
    if (G->swait == 3) clFinish(G->q);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    *rew = G->rewp; *Ys = G->Ysp;
    if (G->verify) {      /* GMPC_SPLIT_VERIFY=1: values seen at the flag vs an explicit read after clFinish */
        size_t nr = (size_t)G->vng, ny = nr * (g->HN + 1) * 12;
        float *a = malloc((nr + ny) * 4), *b = malloc((nr + ny) * 4);
        memcpy(a, G->rewp, nr * 4); memcpy(a + nr, G->Ysp, ny * 4);
        clFinish(G->q);
        clEnqueueReadBuffer(G->q, G->rew, CL_TRUE, 0, nr * 4, b, 0, NULL, NULL);
        clEnqueueReadBuffer(G->q, G->Ys, CL_TRUE, 0, ny * 4, b + nr, 0, NULL, NULL);
        long bad = 0;
        for (size_t i = 0; i < nr + ny; i++) bad += memcmp(a + i, b + i, 4) != 0;
        G->vbad += bad; G->vn += nr + ny;
        if (bad && G->vprint++ < 5) fprintf(stderr, "gmpc: split verify: %ld of %zu values differ at the flag (seq %d)\n", bad, nr + ny, seqv);
        free(a); free(b);
    }
    return fb;
}

/* device timestamps of a split rollout event (ms): queued -> start, start -> end; releases the event */
void gmpc_gpu_split_evtimes(void *ev, double *pre, double *dev)
{
    cl_event e = (cl_event)ev;
    cl_ulong q = 0, s = 0, en = 0;
    clWaitForEvents(1, &e);
    clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_QUEUED, sizeof q, &q, NULL);
    clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_START, sizeof s, &s, NULL);
    clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_END, sizeof en, &en, NULL);
    *pre = ((double)s - (double)q) * 1e-6; *dev = ((double)en - (double)s) * 1e-6;
    clReleaseEvent(e);
}

static int gpu_last(struct gmpc *g, float *rew, float *Ys)
{
    gpu *G = (gpu *)g->impl;
    size_t N1 = g->N + 1;
    if (rew) CK(clEnqueueReadBuffer(G->q, G->rew, CL_TRUE, 0, N1 * 4, rew, 0, NULL, NULL), "read rew");
    if (Ys) CK(clEnqueueReadBuffer(G->q, G->Ys, CL_TRUE, 0, N1 * (g->HN + 1) * 48, Ys, 0, NULL, NULL), "read Ys");
    return 0;
}

static void gpu_close(struct gmpc *g)
{
    gpu *G = (gpu *)g->impl;
    if (G && G->Ys && getenv("GMPC_OPTS") && strstr(getenv("GMPC_OPTS"), "OCC_PROBE")) {
        int oc[2] = {0, 0};
        clEnqueueReadBuffer(G->q, G->Ys, CL_TRUE, (size_t)(g->N + 1) * (g->HN + 1) * 48, 8, oc, 0, NULL, NULL);
        fprintf(stderr, "gmpc: OCC max co-resident rollout work-groups %d (wg %d), active at close %d\n", oc[1], G->wg, oc[0]);
    }
    if (G && G->prof && G->pn)
        fprintf(stderr, "gmpc: PROF per plan (ms): maps %.3f rollouts %.3f updates %.3f (%ld plans)\n", G->pt[0] / G->pn, G->pt[1] / G->pn, G->pt[2] / G->pn, G->pn);
    if (G) {
        cl_mem *m[] = {&G->Pb, &G->x0, &G->patch, &G->img, &G->imgb, &G->Yb[0], &G->Yb[1], &G->Bm, &G->sig, &G->Ys, &G->rew, &G->traj,
                       &G->part, &G->cnt, &G->hout, &G->con, &G->pf, &G->sfl};
        if (G->hp) clEnqueueUnmapMemObject(G->q, G->hout, G->hp, 0, NULL, NULL);
        if (G->tp) clEnqueueUnmapMemObject(G->q, G->traj, G->tp, 0, NULL, NULL);
        if (G->rewp) clEnqueueUnmapMemObject(G->q, G->rew, G->rewp, 0, NULL, NULL);
        if (G->Ysp) clEnqueueUnmapMemObject(G->q, G->Ys, G->Ysp, 0, NULL, NULL);
        if (G->sfp) clEnqueueUnmapMemObject(G->q, G->sfl, (void *)G->sfp, 0, NULL, NULL);
        if (G->q) clFinish(G->q);
        if (G->fverify) fprintf(stderr, "gmpc: flag verify: %ld of %ld values differed at the flag\n", G->vbad, G->vn);
        if (G->verify) fprintf(stderr, "gmpc: split verify: %ld of %ld values differed at the flag\n", G->vbad, G->vn);
        if (G->nflag_fallback && getenv("GMPC_VERBOSE")) fprintf(stderr, "gmpc: %ld flag-wait fallbacks\n", G->nflag_fallback);
        for (unsigned i = 0; i < sizeof m / sizeof m[0]; i++) if (*m[i]) clReleaseMemObject(*m[i]);
        if (G->kroll) clReleaseKernel(G->kroll);
        if (G->kupd) clReleaseKernel(G->kupd);
        if (G->kmaps) clReleaseKernel(G->kmaps);
        if (G->pr) clReleaseProgram(G->pr);
        if (G->q) clReleaseCommandQueue(G->q);
        if (G->ctx) clReleaseContext(G->ctx);
        free(G);
    }
    free(g);
}

static char *inline_includes(const char *s)    /* gmpc_model.h with its two #include "..." lines replaced by the files */
{
    size_t n = strlen(s) + strlen(gmpc_idx_h_src) + strlen(go1_params_h_src) + 1;
    char *o = malloc(n), *w = o;
    const char *p = s;
    while (*p) {
        const char *e = strchr(p, '\n'); size_t l = e ? (size_t)(e - p + 1) : strlen(p);
        if (!strncmp(p, "#include \"gmpc_idx.h\"", 21)) { strcpy(w, gmpc_idx_h_src); w += strlen(w); }
        else if (!strncmp(p, "#include \"go1_params.h\"", 23)) { strcpy(w, go1_params_h_src); w += strlen(w); }
        else if (strncmp(p, "#include \"", 10)) { memcpy(w, p, l); w += l; }
        p += l;
    }
    *w = 0;
    return o;
}

/* debug: build the probe kernels (gmpc.cl, -DPROBE) of this configuration and print, per kernel, the private memory
 * size, the work-group limit and the median time of a 16-repetition call over n work-items (GMPC_PROBE_N, 16384) */
int gmpc_gpu_probe(const gmpc_cfg *c)
{
    setenv("GMPC_PROBE_BUILD", "1", 1);
    gmpc *g = gmpc_gpu_open(c);
    unsetenv("GMPC_PROBE_BUILD");
    if (!g) return -1;
    gpu *G = (gpu *)g->impl;
    const char *names[] = {"k_probe_phase1", "k_probe_solve", "k_probe_phase2", "k_probe_reward", c->model == GMPC_FULL ? "k_fo_roll" : "k_srbd_roll", "k_upd",
                           "k_probe_gp1", "k_probe_gp2"};
    size_t n = getenv("GMPC_PROBE_N") ? atol(getenv("GMPC_PROBE_N")) : 16384;
    cl_int e;
    cl_mem in = clCreateBuffer(G->ctx, CL_MEM_READ_WRITE, 256 * 64 * 4, NULL, &e), out = clCreateBuffer(G->ctx, CL_MEM_READ_WRITE, n * 4 * 100, NULL, &e);
    { int z = 0; clEnqueueFillBuffer(G->q, out, &z, 4, 0, n * 4 * 100, 0, NULL, NULL); }
    float *h = malloc(256 * 64 * 4);
    for (int i = 0; i < 256 * 64; i++) h[i] = 0.01f * (float)((i * 37) % 101) - 0.3f;
    clEnqueueWriteBuffer(G->q, in, CL_TRUE, 0, 256 * 64 * 4, h, 0, NULL, NULL);
    clEnqueueWriteBuffer(G->q, G->Pb, CL_TRUE, 0, GMPC_NP * 4, g->P, 0, NULL, NULL);
    for (unsigned i = 0; i < sizeof names / sizeof names[0]; i++) {
        cl_kernel k = clCreateKernel(G->pr, names[i], &e);
        if (e) continue;
        cl_ulong pm = 0; size_t wgm = 0;
        clGetKernelWorkGroupInfo(k, G->d, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pm, &pm, NULL);
        clGetKernelWorkGroupInfo(k, G->d, CL_KERNEL_WORK_GROUP_SIZE, sizeof wgm, &wgm, NULL);
        double tmed = -1;
        if (!strncmp(names[i], "k_probe", 7)) {
            cl_mem img = G->img ? G->img : in;
            clSetKernelArg(k, 0, sizeof(cl_mem), &G->Pb); clSetKernelArg(k, 1, sizeof(cl_mem), &img);
            clSetKernelArg(k, 2, sizeof(cl_mem), &in); clSetKernelArg(k, 3, sizeof(cl_mem), &out);
            size_t l = wgm < 64 ? wgm : 64; double t[9];
            for (int r = 0; r < 9; r++) {
                cl_event ev; cl_ulong s0, s1;
                clEnqueueNDRangeKernel(G->q, k, 1, NULL, &n, &l, 0, NULL, &ev); clWaitForEvents(1, &ev);
                clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &s0, NULL); clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &s1, NULL);
                t[r] = (s1 - s0) * 1e-6; clReleaseEvent(ev);
            }
            for (int a = 0; a < 9; a++) for (int b = a + 1; b < 9; b++) if (t[b] < t[a]) { double x = t[a]; t[a] = t[b]; t[b] = x; }
            tmed = t[4];
        }
        int reps = !strncmp(names[i], "k_probe_gp", 10) ? 1 : 16;      /* the split probes run their phase once */
        printf("PROBE %s private=%llu wgmax=%zu n=%zu t_ms=%.3f ns_per_call=%.1f\n", names[i], (unsigned long long)pm, wgm, n, tmed,
               tmed > 0 ? tmed * 1e6 / (n * (double)reps) : -1.0);
        clReleaseKernel(k);
    }
    clReleaseMemObject(in); clReleaseMemObject(out); free(h);
    gmpc_close(g);
    return 0;
}

gmpc *gmpc_gpu_open2(const gmpc_cfg *c, int split);
gmpc *gmpc_gpu_open(const gmpc_cfg *c) { return gmpc_gpu_open2(c, 0); }
gmpc *gmpc_gpu_open2(const gmpc_cfg *c, int split)
{
    struct gmpc *g = calloc(1, sizeof *g);
    gpu *G = calloc(1, sizeof *G);
    g->impl = G; g->plan = gpu_plan; g->close = gpu_close; g->last = gpu_last;
    if (gmpc_common_init(g, c)) goto fail;
    int full = c->model == GMPC_FULL;
    cl_int e;
    CKN(clGetPlatformIDs(1, &G->p, NULL), "platform");
    CKN(clGetDeviceIDs(G->p, CL_DEVICE_TYPE_ALL, 1, &G->d, NULL), "device");
    cl_context_properties cp[5] = {CL_CONTEXT_PLATFORM, (cl_context_properties)G->p, 0, 0, 0};
    const char *ph = getenv("GMPC_PERF");
    if (ph && *ph) { cp[2] = 0x40C2; cp[3] = !strcmp(ph, "high") ? 0x40C3 : !strcmp(ph, "low") ? 0x40C5 : 0x40C4; }
    G->ctx = clCreateContext(cp, 1, &G->d, NULL, NULL, &e); CKN(e, "context");
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    G->q = clCreateCommandQueueWithProperties(G->ctx, G->d, qp, &e); CKN(e, "queue");
    G->wait = c->wait_mode;
    G->prof = getenv("GMPC_PROF") && atoi(getenv("GMPC_PROF"));
    G->wg = getenv("GMPC_WG") ? atoi(getenv("GMPC_WG")) : (full ? 64 : 128);
    G->uwg = 64;
    G->ch = getenv("GMPC_CH") ? atoi(getenv("GMPC_CH")) : 256;
    int N1 = c->nsample + 1;
    G->nchunk = (N1 + G->ch - 1) / G->ch;
    /* build options: geometry + every parameter */
    char *opts = malloc(16384), *o = opts;
    o += sprintf(o, "-cl-std=CL3.0 -cl-single-precision-constant %s -DNSAMP=%d -DHZ=%d -DHN=%d -DNSUB=%d -DWG=%d -DUWG=%d -DCH=%d -DFULL=%d",
                 getenv("GMPC_STRICT") && atoi(getenv("GMPC_STRICT")) ? "" : "-cl-fast-relaxed-math",
                 c->nsample, g->H, g->HN, full ? c->nsub : 1, G->wg, G->uwg, G->ch, full);
    {
        int kf = (int)lround(0.20 / c->map_res) | 1, ke = (int)lround(0.06 / c->map_res) | 1;
        if (kf < 3) kf = 3;
        if (ke < 3) ke = 3;
        o += sprintf(o, " -DFILLK=%d -DEDGEK=%d -DCOSTV1=%d", kf, ke, g->P[GP_COSTV1] > 0);
        if (g->P[GP_WTAU] > 0 || g->P[GP_WPOS] > 0) o += sprintf(o, " -DWEN=1");     /* gmpc-efficient energy cost (off: options unchanged) */
    }
    for (int i = 0; i < GMPC_NP; i++) {
        if (dyn(g->P, i)) o += sprintf(o, " -DPRMV_%d=P[%d]", i, i);
        else o += sprintf(o, " -DPRMV_%d=%.9ef", i, g->P[i]);
    }
    if (getenv("GMPC_OPTS")) o += sprintf(o, " %s", getenv("GMPC_OPTS"));
    if (getenv("GMPC_PROBE_BUILD")) o += sprintf(o, " -DPROBE");
    G->ilp2 = full && getenv("GMPC_ILP2") && atoi(getenv("GMPC_ILP2"));
    G->split = split;
    if (split && (!full || G->ilp2)) { fprintf(stderr, "gmpc: split mode needs the full-order one-sample kernel\n"); free(opts); goto fail; }
    if (split) o += sprintf(o, " -DSPLIT=1");
    G->fverify = !split && getenv("GMPC_FLAG_VERIFY") && atoi(getenv("GMPC_FLAG_VERIFY"));
    G->swait = split && getenv("GMPC_SPLIT_WAIT") ? atoi(getenv("GMPC_SPLIT_WAIT")) : 0;
    G->ywrite = !getenv("GMPC_SPLIT_YWRITE") || atoi(getenv("GMPC_SPLIT_YWRITE"));
    G->verify = split && getenv("GMPC_SPLIT_VERIFY") && atoi(getenv("GMPC_SPLIT_VERIFY"));
    if (G->ilp2) o += sprintf(o, " -DFO_ILP2=1");
    char *m1 = inline_includes(gmpc_model_h_src);
    const char *srcs[3] = {m1, gmpc_gen_h_src, gmpc_cl_src};
    if (getenv("GMPC_DUMPSRC")) {
        FILE *f = fopen(getenv("GMPC_DUMPSRC"), "w");
        if (f) { fprintf(f, "// opts: %s\n", opts); for (int i = 0; i < 3; i++) fputs(srcs[i], f); fclose(f); }
    }
    double tb = gmpc_now_ms();
    G->pr = clCreateProgramWithSource(G->ctx, 3, srcs, NULL, &e); CKN(e, "program");
    if (clBuildProgram(G->pr, 1, &G->d, opts, NULL, NULL)) {
        static char log[1 << 16];
        clGetProgramBuildInfo(G->pr, G->d, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        fprintf(stderr, "gmpc: build failed:\n%s\n", log);
        free(m1); free(opts); goto fail;
    }
    G->build_ms = gmpc_now_ms() - tb;
    free(m1); free(opts);
    G->kroll = clCreateKernel(G->pr, full ? "k_fo_roll" : "k_srbd_roll", &e); CKN(e, "kroll");
    G->kupd = clCreateKernel(G->pr, "k_upd", &e); CKN(e, "kupd");
    int H = g->H, K = g->HN + 1, NK = K * 12;
    G->Pb = mk(G, GMPC_NP * 4, &e); CKN(e, "buf");
    G->x0 = mk(G, 37 * 4, &e); CKN(e, "buf");
    G->Yb[0] = mk(G, (NK + 8) * 4, &e); CKN(e, "buf");
    G->Yb[1] = mk(G, (NK + 8) * 4, &e); CKN(e, "buf");
    G->hout = clCreateBuffer(G->ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, (NK + 8) * 4, NULL, &e); CKN(e, "buf");
    G->hp = clEnqueueMapBuffer(G->q, G->hout, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, (NK + 8) * 4, 0, NULL, NULL, &e); CKN(e, "map");
    memset(G->hp, 0, (NK + 8) * 4);
    G->Bm = clCreateBuffer(G->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)H * K * 4, g->Bf, &e); CKN(e, "buf");
    G->sig = clCreateBuffer(G->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof g->sig, g->sig, &e); CKN(e, "buf");
    if (split) {          /* host-visible, persistently mapped: the host reads the GPU's rewards / samples after the flag */
        G->Ys = clCreateBuffer(G->ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, (size_t)N1 * NK * 4 + 64, NULL, &e); CKN(e, "buf");
        G->Ysp = clEnqueueMapBuffer(G->q, G->Ys, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, (size_t)N1 * NK * 4, 0, NULL, NULL, &e); CKN(e, "map");
        G->rew = clCreateBuffer(G->ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, (size_t)N1 * 4, NULL, &e); CKN(e, "buf");
        G->rewp = clEnqueueMapBuffer(G->q, G->rew, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, (size_t)N1 * 4, 0, NULL, NULL, &e); CKN(e, "map");
        G->sfl = clCreateBuffer(G->ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 64, NULL, &e); CKN(e, "buf");
        G->sfp = clEnqueueMapBuffer(G->q, G->sfl, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, 64, 0, NULL, NULL, &e); CKN(e, "map");
        *G->sfp = 0;
    } else {
    G->Ys = mk(G, (size_t)N1 * NK * 4 + 64, &e); CKN(e, "buf");     /* + 64 B: OCC_PROBE counters */
    G->rew = mk(G, (size_t)N1 * 4, &e); CKN(e, "buf");
    }
    G->traj = clCreateBuffer(G->ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, (size_t)H * 37 * 4, NULL, &e); CKN(e, "buf");
    G->tp = clEnqueueMapBuffer(G->q, G->traj, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, (size_t)H * 37 * 4, 0, NULL, NULL, &e); CKN(e, "map");
    G->part = mk(G, (size_t)G->nchunk * (NK + 1) * 4, &e); CKN(e, "buf");
    {
        int z = 0;
        G->cnt = clCreateBuffer(G->ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, 4, &z, &e); CKN(e, "buf");
    }
    if (full) {
        int n = c->map_n;
        G->patch = mk(G, (size_t)n * n * 4, &e); CKN(e, "buf");
        cl_image_format fm = {CL_RGBA, CL_FLOAT};
        cl_image_desc ds = {CL_MEM_OBJECT_IMAGE2D, (size_t)n, (size_t)n, 0, 0, 0, 0, 0, 0, {NULL}};
        G->img = clCreateImage(G->ctx, CL_MEM_READ_WRITE, &fm, &ds, NULL, &e); CKN(e, "image");
        G->imgb = clCreateImage(G->ctx, CL_MEM_READ_WRITE, &fm, &ds, NULL, &e); CKN(e, "image");
        G->kmaps = clCreateKernel(G->pr, "k_maps", &e); CKN(e, "kmaps");
        CKN(clSetKernelArg(G->kmaps, 0, sizeof(cl_mem), &G->patch), "arg");
        CKN(clSetKernelArg(G->kmaps, 1, sizeof(cl_mem), &G->img), "arg");
        CKN(clSetKernelArg(G->kmaps, 2, sizeof(cl_mem), &G->imgb), "arg");
        G->gmaps = (size_t)((n * n + 63) / 64) * 64;
        /* k_fo_roll(P, mapa, mapb, x0, Yb, Bm, sig, Ys, rew, traj, seed, it) */
        cl_mem a[] = {G->Pb, G->img, G->imgb, G->x0, G->Yb[0], G->Bm, G->sig, G->Ys, G->rew, G->traj};
        for (int i = 0; i < 10; i++) CKN(clSetKernelArg(G->kroll, i, sizeof(cl_mem), &a[i]), "arg");
        if (split) {      /* k_fo_roll(..., seed, it, nend, scnt, sflag, seqv) */
            CKN(clSetKernelArg(G->kroll, 13, sizeof(cl_mem), &G->cnt), "arg");
            CKN(clSetKernelArg(G->kroll, 14, sizeof(cl_mem), &G->sfl), "arg");
        }
        int nw = G->ilp2 ? (N1 + 1) / 2 : N1;      /* GMPC_ILP2: two samples per work-item (opt-in) */
        G->groll = (size_t)((4 * nw + G->wg - 1) / G->wg) * G->wg;
    } else {
        G->con = mk(G, (size_t)H * 16, &e); CKN(e, "buf");
        G->pf = mk(G, (size_t)H * 48, &e); CKN(e, "buf");
        /* k_srbd_roll(P, x0, Yb, Bm, sig, con, pf, Ys, rew, traj, seed, it) */
        cl_mem a[] = {G->Pb, G->x0, G->Yb[0], G->Bm, G->sig, G->con, G->pf, G->Ys, G->rew, G->traj};
        for (int i = 0; i < 10; i++) CKN(clSetKernelArg(G->kroll, i, sizeof(cl_mem), &a[i]), "arg");
        G->groll = (size_t)((N1 + G->wg - 1) / G->wg) * G->wg;
    }
    G->lroll = G->wg;
    /* k_upd(rew, Ys, part, Yout, seqv, cnt) */
    cl_mem a[] = {G->rew, G->Ys, G->part, G->Yb[1]};
    for (int i = 0; i < 4; i++) CKN(clSetKernelArg(G->kupd, i, sizeof(cl_mem), &a[i]), "arg");
    CKN(clSetKernelArg(G->kupd, 5, sizeof(cl_mem), &G->cnt), "arg");
    G->lupd = G->uwg; G->gupd = (size_t)G->nchunk * G->uwg;
    {
        size_t pm = 0, wgm = 0;
        clGetKernelWorkGroupInfo(G->kroll, G->d, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pm, &pm, NULL);
        clGetKernelWorkGroupInfo(G->kroll, G->d, CL_KERNEL_WORK_GROUP_SIZE, sizeof wgm, &wgm, NULL);
        if (getenv("GMPC_VERBOSE"))
            fprintf(stderr, "gmpc: gpu build %.0f ms, roll wg %d (max %zu, private %zu B), groups %zu, update groups %d\n",
                    G->build_ms, G->wg, wgm, pm, G->groll / G->wg, G->nchunk);
        if ((size_t)G->wg > wgm) { fprintf(stderr, "gmpc: work-group %d > kernel max %zu\n", G->wg, wgm); goto fail; }
    }
    return g;
fail:
    gpu_close(g);
    return NULL;
}
