/* emap OpenCL backend (Adreno 623). One context + in-order queue; per update: [depth write], k_pts, k_fuse, k_fill,
 * k_maps. Outputs (filled | fmax | cost | sequence flag) live in one persistently mapped host-visible buffer
 * (CL_MEM_ALLOC_HOST_PTR); the host flushes and polls the flag (2 s timeout -> clFinish), no clFinish on the normal path.
 * Env: EMAP_PERF=high|normal|low (cl_qcom_perf_hint), EMAP_OPTS (extra build options), EMAP_WG (default 64),
 * EMAP_PROF=1 (profiling queue: per-kernel device times in t_ms[0..3] = pts, fuse, fill, maps). */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "emap_int.h"
#include "emap_cl.h"          /* static const char emap_cl_src[] (generated from emap.cl) */

typedef struct {
    cl_platform_id p; cl_device_id d; cl_context ctx; cl_command_queue q; cl_program pr;
    cl_kernel kp, kf, kfl, km, knop;
    cl_mem dep, xr, yr, zk, vk, h[2], v[2], hv, fim, hout, cnt;
    float *depth, *hp;
    int cur, seq, prof;
    size_t wg;
    long nfallback;
} gpu;

#define CK(x, s) do { cl_int e_ = (x); if (e_ != CL_SUCCESS) { fprintf(stderr, "emap gpu: %s failed (%d)\n", s, e_); return -1; } } while (0)
#define CKN(e, s) do { if ((e) != CL_SUCCESS) { fprintf(stderr, "emap gpu: %s failed (%d)\n", s, (int)(e)); goto fail; } } while (0)

static size_t rup(size_t a, size_t b) { return (a + b - 1) / b * b; }

static int gpu_update(emap *m, const emap_pose *p, emap_out *o)
{
    gpu *G = m->impl;
    const emap_cfg *c = &m->c;
    const int n = c->n;
    double t0 = emap_now_ms();
    int dx, dy;
    emap_scroll(m, p, &dx, &dy);
    cl_event ev[4] = {0};
    if (!c->gpu_in_map) CK(clEnqueueWriteBuffer(G->q, G->dep, CL_FALSE, 0, sizeof(float) * (size_t)c->W * c->H, G->depth, 0, NULL, NULL), "write depth");
    float a[14];
    memcpy(a, p->cam_R, 36); memcpy(a + 9, p->cam_t, 12); a[12] = (float)m->cx; a[13] = (float)m->cy;
    for (int k = 0; k < 14; k++) CK(clSetKernelArg(G->kp, 5 + k, sizeof(float), a + k), "arg");
    size_t gp = rup((size_t)c->W * c->H, G->wg), gc = rup((size_t)n * n, G->wg);
    CK(clEnqueueNDRangeKernel(G->q, G->kp, 1, NULL, &gp, &G->wg, 0, NULL, G->prof ? &ev[0] : NULL), "k_pts");
    cl_mem ho = G->h[G->cur], vo = G->v[G->cur], hn = G->h[G->cur ^ 1], vn = G->v[G->cur ^ 1];
    CK(clSetKernelArg(G->kf, 0, sizeof(cl_mem), &ho), "arg");
    CK(clSetKernelArg(G->kf, 1, sizeof(cl_mem), &vo), "arg");
    CK(clSetKernelArg(G->kf, 2, sizeof(cl_mem), &hn), "arg");
    CK(clSetKernelArg(G->kf, 3, sizeof(cl_mem), &vn), "arg");
    CK(clSetKernelArg(G->kf, 6, sizeof(int), &dx), "arg");
    CK(clSetKernelArg(G->kf, 7, sizeof(int), &dy), "arg");
    CK(clEnqueueNDRangeKernel(G->q, G->kf, 1, NULL, &gc, &G->wg, 0, NULL, G->prof ? &ev[1] : NULL), "k_fuse");
    CK(clSetKernelArg(G->kfl, 3, sizeof(float), &p->fallback), "arg");
    size_t g2[2] = {rup((size_t)n, 16), rup((size_t)n, 16)}, l2[2] = {16, 16};
    CK(clEnqueueNDRangeKernel(G->q, G->kfl, 2, NULL, g2, l2, 0, NULL, G->prof ? &ev[2] : NULL), "k_fill");
    int seqv = ++G->seq;
    CK(clSetKernelArg(G->km, 2, sizeof(int), &seqv), "arg");
    CK(clEnqueueNDRangeKernel(G->q, G->km, 2, NULL, g2, l2, 0, NULL, G->prof ? &ev[3] : NULL), "k_maps");
    double t1 = emap_now_ms();
    clFlush(G->q);
    volatile int *flag = (volatile int *)(G->hp + 3 * (size_t)n * n);
    double tl = t1 + 2000;
    while (*flag != seqv) if (emap_now_ms() > tl) { G->nfallback++; clFinish(G->q); break; }
    double t2 = emap_now_ms();
    G->cur ^= 1;
    o->filled = G->hp; o->fmax = G->hp + (size_t)n * n; o->cost = G->hp + 2 * (size_t)n * n;
    o->cx = m->cx; o->cy = m->cy; o->npts = -1;
    o->t_ms[0] = t1 - t0; o->t_ms[1] = t2 - t1; o->t_ms[2] = o->t_ms[3] = 0; o->t_ms[4] = t2 - t0;
    if (G->prof) {
        clFinish(G->q);
        double d[4];
        for (int k = 0; k < 4; k++) {
            cl_ulong s = 0, e = 0;
            clGetEventProfilingInfo(ev[k], CL_PROFILING_COMMAND_START, sizeof s, &s, NULL);
            clGetEventProfilingInfo(ev[k], CL_PROFILING_COMMAND_END, sizeof e, &e, NULL);
            d[k] = (e - s) * 1e-6;
            clReleaseEvent(ev[k]);
        }
        o->t_ms[0] = d[0]; o->t_ms[1] = d[1]; o->t_ms[2] = d[2]; o->t_ms[3] = d[3];   /* device times: pts, fuse, fill, maps */
    }
    return 0;
}

static int gpu_state(emap *m, float *h, float *v)
{
    gpu *G = m->impl;
    size_t b = sizeof(float) * (size_t)m->c.n * m->c.n;
    if (h) CK(clEnqueueReadBuffer(G->q, G->h[G->cur], CL_TRUE, 0, b, h, 0, NULL, NULL), "read h");
    if (v) CK(clEnqueueReadBuffer(G->q, G->v[G->cur], CL_TRUE, 0, b, v, 0, NULL, NULL), "read v");
    return 0;
}
static float *gpu_depth(emap *m) { return ((gpu *)m->impl)->depth; }
static void gpu_prewarm(emap *m)
{
    gpu *G = m->impl;
    size_t g = 64;
    clEnqueueNDRangeKernel(G->q, G->knop, 1, NULL, &g, &g, 0, NULL, NULL);
    clFlush(G->q);
}
static void gpu_close(emap *m)
{
    gpu *G = m->impl;
    if (G->q) clFinish(G->q);
    if (G->nfallback) fprintf(stderr, "emap gpu: %ld flag-wait fallbacks\n", G->nfallback);
    cl_mem *ms[] = {&G->dep, &G->xr, &G->yr, &G->zk, &G->vk, &G->h[0], &G->h[1], &G->v[0], &G->v[1], &G->hv, &G->fim, &G->hout, &G->cnt};
    for (unsigned i = 0; i < sizeof ms / sizeof ms[0]; i++) if (*ms[i]) clReleaseMemObject(*ms[i]);
    if (!m->c.gpu_in_map) free(G->depth);
    if (G->kp) clReleaseKernel(G->kp);
    if (G->kf) clReleaseKernel(G->kf);
    if (G->kfl) clReleaseKernel(G->kfl);
    if (G->km) clReleaseKernel(G->km);
    if (G->knop) clReleaseKernel(G->knop);
    if (G->pr) clReleaseProgram(G->pr);
    if (G->q) clReleaseCommandQueue(G->q);
    if (G->ctx) clReleaseContext(G->ctx);
    free(G);
    emap_common_free(m); free(m);
}

emap *emap_gpu_open(const emap_cfg *c)
{
    emap *m = calloc(1, sizeof *m);
    gpu *G = calloc(1, sizeof *G);
    emap_common_init(m, c);
    m->impl = G; m->update = gpu_update; m->state = gpu_state; m->depth = gpu_depth; m->close = gpu_close; m->prewarm = gpu_prewarm;
    const int n = c->n;
    const size_t nn = (size_t)n * n, npx = (size_t)c->W * c->H;
    cl_int e;
    CKN(clGetPlatformIDs(1, &G->p, NULL), "platform");
    CKN(clGetDeviceIDs(G->p, CL_DEVICE_TYPE_ALL, 1, &G->d, NULL), "device");
    cl_context_properties cp[5] = {CL_CONTEXT_PLATFORM, (cl_context_properties)G->p, 0, 0, 0};
    const char *ph = getenv("EMAP_PERF");
    if (ph && *ph) { cp[2] = 0x40C2; cp[3] = !strcmp(ph, "high") ? 0x40C3 : !strcmp(ph, "low") ? 0x40C5 : 0x40C4; }
    G->ctx = clCreateContext(cp, 1, &G->d, NULL, NULL, &e); CKN(e, "context");
    G->prof = getenv("EMAP_PROF") && atoi(getenv("EMAP_PROF"));
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, G->prof ? CL_QUEUE_PROFILING_ENABLE : 0, 0};
    G->q = clCreateCommandQueueWithProperties(G->ctx, G->d, qp, &e); CKN(e, "queue");
    G->wg = getenv("EMAP_WG") ? (size_t)atoi(getenv("EMAP_WG")) : 64;
    /* build options + the fill offset table */
    size_t ol = 4096 + 24 * (size_t)m->noff;
    char *opts = malloc(ol), *o = opts;
    o += sprintf(o, "-cl-std=CL3.0 -cl-single-precision-constant -DN=%d -DW=%d -DH=%d -DKF=%d -DKE=%d -DNOFF=%d -DFR=%d "
                 "-DRESF=%.9ef -DHALF=%.9ef -DLO=%.9ef -DHI=%.9ef -DSN=%.9ef -DIV=%.9ef -DTV=%.9ef %s",
                 n, c->W, c->H, m->kf / 2, m->ke / 2, m->noff, c->fill_r, (float)c->res, (float)((n - 1) / 2.0), c->min_range,
                 c->max_range, c->sensor_noise, c->init_var, c->time_var, getenv("EMAP_OPTS") ? getenv("EMAP_OPTS") : "");
    char *tab = malloc(24 * (size_t)(m->noff + 1) + 64), *t = tab;
    t += sprintf(t, "#define OFFS ");
    for (int k = 0; k < m->noff; k++) t += sprintf(t, "(short2)(%d,%d),", m->off[2 * k], m->off[2 * k + 1]);
    t += sprintf(t, "(short2)(0,0)\n");
    const char *srcs[2] = {tab, emap_cl_src};
    G->pr = clCreateProgramWithSource(G->ctx, 2, srcs, NULL, &e); CKN(e, "program");
    if (clBuildProgram(G->pr, 1, &G->d, opts, NULL, NULL)) {
        static char log[1 << 16];
        clGetProgramBuildInfo(G->pr, G->d, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        fprintf(stderr, "emap gpu: build failed:\n%s\n", log);
        free(opts); free(tab); goto fail;
    }
    free(opts); free(tab);
    G->kp = clCreateKernel(G->pr, "k_pts", &e); CKN(e, "k_pts");
    G->kf = clCreateKernel(G->pr, "k_fuse", &e); CKN(e, "k_fuse");
    G->kfl = clCreateKernel(G->pr, "k_fill", &e); CKN(e, "k_fill");
    G->km = clCreateKernel(G->pr, "k_maps", &e); CKN(e, "k_maps");
    G->knop = clCreateKernel(G->pr, "k_nop", &e); CKN(e, "k_nop");
    if (c->gpu_in_map) {
        G->dep = clCreateBuffer(G->ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, 4 * npx, NULL, &e); CKN(e, "buf");
        G->depth = clEnqueueMapBuffer(G->q, G->dep, CL_TRUE, CL_MAP_WRITE, 0, 4 * npx, 0, NULL, NULL, &e); CKN(e, "map");
    } else {
        G->dep = clCreateBuffer(G->ctx, CL_MEM_READ_ONLY, 4 * npx, NULL, &e); CKN(e, "buf");
        if (posix_memalign((void **)&G->depth, 64, 4 * npx)) goto fail;
    }
    G->xr = clCreateBuffer(G->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 4 * (size_t)c->W, m->xr, &e); CKN(e, "buf");
    G->yr = clCreateBuffer(G->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 4 * (size_t)c->H, m->yr, &e); CKN(e, "buf");
    {
        int *z = malloc(4 * nn), *v = malloc(4 * nn);
        float *h0 = calloc(nn, 4), *v0 = malloc(4 * nn);
        for (size_t i = 0; i < nn; i++) { z[i] = (int)0x80000000; v[i] = 0x7fffffff; v0[i] = c->init_var; }
        G->zk = clCreateBuffer(G->ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, 4 * nn, z, &e); CKN(e, "buf");
        G->vk = clCreateBuffer(G->ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, 4 * nn, v, &e); CKN(e, "buf");
        for (int k = 0; k < 2; k++) {
            G->h[k] = clCreateBuffer(G->ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, 4 * nn, h0, &e); CKN(e, "buf");
            G->v[k] = clCreateBuffer(G->ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, 4 * nn, v0, &e); CKN(e, "buf");
        }
        free(z); free(v); free(h0); free(v0);
    }
    cl_image_format fm = {CL_RGBA, CL_FLOAT};
    cl_image_desc ds = {CL_MEM_OBJECT_IMAGE2D, (size_t)n, (size_t)n, 0, 0, 0, 0, 0, 0, {NULL}};
    G->hv = clCreateImage(G->ctx, CL_MEM_READ_WRITE, &fm, &ds, NULL, &e); CKN(e, "image");
    G->fim = clCreateImage(G->ctx, CL_MEM_READ_WRITE, &fm, &ds, NULL, &e); CKN(e, "image");
    G->hout = clCreateBuffer(G->ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 4 * (3 * nn + 16), NULL, &e); CKN(e, "buf");
    G->hp = clEnqueueMapBuffer(G->q, G->hout, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, 4 * (3 * nn + 16), 0, NULL, NULL, &e); CKN(e, "map");
    memset(G->hp, 0, 4 * (3 * nn + 16));
    {
        int z = 0;
        G->cnt = clCreateBuffer(G->ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, 4, &z, &e); CKN(e, "buf");
    }
    /* static kernel arguments */
    CKN(clSetKernelArg(G->kp, 0, sizeof(cl_mem), &G->dep), "arg");
    CKN(clSetKernelArg(G->kp, 1, sizeof(cl_mem), &G->xr), "arg");
    CKN(clSetKernelArg(G->kp, 2, sizeof(cl_mem), &G->yr), "arg");
    CKN(clSetKernelArg(G->kp, 3, sizeof(cl_mem), &G->zk), "arg");
    CKN(clSetKernelArg(G->kp, 4, sizeof(cl_mem), &G->vk), "arg");
    CKN(clSetKernelArg(G->kf, 4, sizeof(cl_mem), &G->zk), "arg");
    CKN(clSetKernelArg(G->kf, 5, sizeof(cl_mem), &G->vk), "arg");
    CKN(clSetKernelArg(G->kf, 8, sizeof(cl_mem), &G->hv), "arg");
    CKN(clSetKernelArg(G->kfl, 0, sizeof(cl_mem), &G->hv), "arg");
    CKN(clSetKernelArg(G->kfl, 1, sizeof(cl_mem), &G->fim), "arg");
    CKN(clSetKernelArg(G->kfl, 2, sizeof(cl_mem), &G->hout), "arg");
    CKN(clSetKernelArg(G->km, 0, sizeof(cl_mem), &G->fim), "arg");
    CKN(clSetKernelArg(G->km, 1, sizeof(cl_mem), &G->hout), "arg");
    CKN(clSetKernelArg(G->km, 3, sizeof(cl_mem), &G->cnt), "arg");
    CKN(clSetKernelArg(G->knop, 0, sizeof(cl_mem), &G->cnt), "arg");
    clFinish(G->q);
    return m;
fail:
    gpu_close(m);
    return NULL;
}
