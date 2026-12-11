/* emap CPU backend: NEON (aarch64) / RVV (riscv64, k1-envelope) back-projection / transform / binning, scalar scatter into per-thread cell
 * arrays, OpenMP threads (one parallel region per update; image rows split across threads for the points, grid rows
 * for the other stages). Build: -O3 -fopenmp [-march=armv8.2-a]. Pin with GOMP_CPU_AFFINITY. */
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "emap_int.h"
#include "../../k3_place.h"
#if defined(__aarch64__) && !defined(EMAP_SCALAR)
#include <arm_neon.h>
#define EMAP_NEON 1
#endif
#if defined(__riscv_vector) && !defined(EMAP_SCALAR)
#include <riscv_vector.h>
#define EMAP_RVV 1          /* k1-envelope (SpacemiT K1 X60): the NEON row path in RVV (same op order, no fusion) */
#endif

/* EMAP_CPUS=c0,c1,.. (k3-rocky): OpenMP thread t runs on the t-th CPU, placed by itself (k3_place.h; on the K3 an
 * A100 CPU needs the thread's own TID registered, which GOMP_CPU_AFFINITY cannot do). Thread 0 is the caller, which
 * must already be on c0 (emap_bench places its body thread first). Each update counts threads found off their CPU. */
static int g_place_miss;
int emap_cpu_place_misses(void) { return g_place_miss; }
__attribute__((noinline)) static void place_omp(int t)
{
    const int c = k3_cpu_list_at(getenv("EMAP_CPUS"), t);
    if (c >= 0 && sched_getcpu() != c && k3_place_self(c)) exit(4);
}
static void check_omp(int t)
{
    const int c = k3_cpu_list_at(getenv("EMAP_CPUS"), t);
    if (c >= 0 && sched_getcpu() != c) __atomic_fetch_add(&g_place_miss, 1, __ATOMIC_RELAXED);
}

#define ZNONE (-1e9f)
#define VNONE (1e9f)

typedef struct {
    float *depth;
    float *h[2], *v[2];
    int cur;
    float *zk, *vk;          /* T x n^2: per-thread max height / min variance of this frame's points */
    float *filled, *fmax, *cost, *t0, *t1, *t2;
    unsigned char *valid;
    int *sat;                /* (n + 1)^2 integral image of valid (fill: skip the search when no valid cell is in the box) */
    int *lin;                /* T x W: row buffers */
    float *rz, *rv;
    int T, npts[64];
    /* options (emap_cfg.vis / fuse_mean / outlier) */
    int *rowcnt, *rowst;     /* H: valid pixels per image row, global ordinal of each row's first valid pixel */
    int *pen;                /* n^2: visibility penetrations this update */
    unsigned char *hitm;     /* n^2: cell hit by this frame's points */
    float *zs, *zc, *zq;     /* T x n^2: per-thread sum, count, sum of squares of this frame's points (fuse_mean) */
    int vrays[64], vpen[64];
} cpu;

static inline float fmaxf_(float a, float b) { return a > b ? a : b; }
static inline float fminf_(float a, float b) { return a < b ? a : b; }

/* one image row -> per-pixel cell index (or -1), world height, measurement variance */
static int row_points(const emap *m, const float *P, const float *dep, float yv, int *lin, float *rz, float *rv)
{
    const emap_cfg *c = &m->c;
    const int W = c->W, n = c->n;
    const float resf = (float)c->res, half = (float)((n - 1) / 2.0), c0 = (float)m->cx, c1 = (float)m->cy;
    const float lo = c->min_range, hi = c->max_range, sn = c->sensor_noise;
    int u = 0, cnt = 0;
#ifdef EMAP_NEON
    const float32x4_t R00 = vdupq_n_f32(P[0]), R01 = vdupq_n_f32(P[1]), R02 = vdupq_n_f32(P[2]);
    const float32x4_t R10 = vdupq_n_f32(P[3]), R11 = vdupq_n_f32(P[4]), R12 = vdupq_n_f32(P[5]);
    const float32x4_t R20 = vdupq_n_f32(P[6]), R21 = vdupq_n_f32(P[7]), R22 = vdupq_n_f32(P[8]);
    const float32x4_t T0 = vdupq_n_f32(P[9]), T1 = vdupq_n_f32(P[10]), T2 = vdupq_n_f32(P[11]);
    const float32x4_t vy = vdupq_n_f32(yv), vlo = vdupq_n_f32(lo), vhi = vdupq_n_f32(hi), vres = vdupq_n_f32(resf);
    const float32x4_t vh = vdupq_n_f32(half), vc0 = vdupq_n_f32(c0), vc1 = vdupq_n_f32(c1), vsn = vdupq_n_f32(sn);
    const float32x4_t ve = vdupq_n_f32(1e-6f);
    const int32x4_t vn = vdupq_n_s32(n), vm1 = vdupq_n_s32(-1), z4 = vdupq_n_s32(0);
    for (; u + 4 <= W; u += 4) {
        float32x4_t dz = vld1q_f32(dep + u), xr = vld1q_f32(m->xr + u);
        uint32x4_t ok = vandq_u32(vcgtq_f32(dz, vlo), vcltq_f32(dz, vhi));
        float32x4_t x = vmulq_f32(xr, dz), y = vmulq_f32(vy, dz), z = vnegq_f32(dz);
        float32x4_t wx = vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(x, R00), vmulq_f32(y, R01)), vmulq_f32(z, R02)), T0);
        float32x4_t wy = vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(x, R10), vmulq_f32(y, R11)), vmulq_f32(z, R12)), T1);
        float32x4_t wz = vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(x, R20), vmulq_f32(y, R21)), vmulq_f32(z, R22)), T2);
        int32x4_t ix = vcvtnq_s32_f32(vaddq_f32(vdivq_f32(vsubq_f32(wx, vc0), vres), vh));
        int32x4_t iy = vcvtnq_s32_f32(vaddq_f32(vdivq_f32(vsubq_f32(wy, vc1), vres), vh));
        uint32x4_t in = vandq_u32(vandq_u32(vcgeq_s32(ix, z4), vcltq_s32(ix, vn)), vandq_u32(vcgeq_s32(iy, z4), vcltq_s32(iy, vn)));
        float32x4_t r = vsqrtq_f32(vaddq_f32(vaddq_f32(vmulq_f32(x, x), vmulq_f32(y, y)), vmulq_f32(z, z)));
        float32x4_t s = vmulq_f32(vmulq_f32(vsn, r), r);
        float32x4_t mv = vaddq_f32(vmulq_f32(s, s), ve);
        int32x4_t l = vaddq_s32(vmulq_s32(iy, vn), ix);
        l = vbslq_s32(vandq_u32(ok, in), l, vm1);
        vst1q_s32(lin + u, l); vst1q_f32(rz + u, wz); vst1q_f32(rv + u, mv);
        cnt -= vaddvq_s32(vreinterpretq_s32_u32(ok));
    }
#endif
#ifdef EMAP_RVV
    for (size_t vl; u < W; u += vl) {
        vl = __riscv_vsetvl_e32m2((size_t)(W - u));
        vfloat32m2_t dz = __riscv_vle32_v_f32m2(dep + u, vl), xr = __riscv_vle32_v_f32m2(m->xr + u, vl);
        vbool16_t ok = __riscv_vmand_mm_b16(__riscv_vmfgt_vf_f32m2_b16(dz, lo, vl), __riscv_vmflt_vf_f32m2_b16(dz, hi, vl), vl);
        vfloat32m2_t x = __riscv_vfmul_vv_f32m2(xr, dz, vl), y = __riscv_vfmul_vf_f32m2(dz, yv, vl), z = __riscv_vfneg_v_f32m2(dz, vl);
#define EMAP_RW(a, b, c, t) __riscv_vfadd_vf_f32m2(__riscv_vfadd_vv_f32m2(__riscv_vfadd_vv_f32m2(__riscv_vfmul_vf_f32m2(x, a, vl), \
            __riscv_vfmul_vf_f32m2(y, b, vl), vl), __riscv_vfmul_vf_f32m2(z, c, vl), vl), t, vl)
        vfloat32m2_t wx = EMAP_RW(P[0], P[1], P[2], P[9]), wy = EMAP_RW(P[3], P[4], P[5], P[10]), wz = EMAP_RW(P[6], P[7], P[8], P[11]);
#undef EMAP_RW
        /* vfcvt.x.f with the default (round-to-nearest-even) rounding mode = vcvtnq / nearbyintf */
        vint32m2_t ix = __riscv_vfcvt_x_f_v_i32m2(__riscv_vfadd_vf_f32m2(__riscv_vfdiv_vf_f32m2(__riscv_vfsub_vf_f32m2(wx, c0, vl), resf, vl), half, vl), vl);
        vint32m2_t iy = __riscv_vfcvt_x_f_v_i32m2(__riscv_vfadd_vf_f32m2(__riscv_vfdiv_vf_f32m2(__riscv_vfsub_vf_f32m2(wy, c1, vl), resf, vl), half, vl), vl);
        vbool16_t in = __riscv_vmand_mm_b16(__riscv_vmand_mm_b16(__riscv_vmsge_vx_i32m2_b16(ix, 0, vl), __riscv_vmslt_vx_i32m2_b16(ix, n, vl), vl),
                                            __riscv_vmand_mm_b16(__riscv_vmsge_vx_i32m2_b16(iy, 0, vl), __riscv_vmslt_vx_i32m2_b16(iy, n, vl), vl), vl);
        vfloat32m2_t r = __riscv_vfsqrt_v_f32m2(__riscv_vfadd_vv_f32m2(__riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(x, x, vl),
                                                __riscv_vfmul_vv_f32m2(y, y, vl), vl), __riscv_vfmul_vv_f32m2(z, z, vl), vl), vl);
        vfloat32m2_t sv = __riscv_vfmul_vv_f32m2(__riscv_vfmul_vf_f32m2(r, sn, vl), r, vl);
        vfloat32m2_t mv = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(sv, sv, vl), 1e-6f, vl);
        vint32m2_t l = __riscv_vadd_vv_i32m2(__riscv_vmul_vx_i32m2(iy, n, vl), ix, vl);
        l = __riscv_vmerge_vvm_i32m2(__riscv_vmv_v_x_i32m2(-1, vl), l, __riscv_vmand_mm_b16(ok, in, vl), vl);
        __riscv_vse32_v_i32m2(lin + u, l, vl); __riscv_vse32_v_f32m2(rz + u, wz, vl); __riscv_vse32_v_f32m2(rv + u, mv, vl);
        cnt += (int)__riscv_vcpop_m_b16(ok, vl);
    }
#endif
    for (; u < W; u++) {
        float dz = dep[u];
        int ok = dz > lo && dz < hi;
        float x = m->xr[u] * dz, y = yv * dz, z = -dz;
        float wx = x * P[0] + y * P[1] + z * P[2] + P[9];
        float wy = x * P[3] + y * P[4] + z * P[5] + P[10];
        float wz = x * P[6] + y * P[7] + z * P[8] + P[11];
        int ix = (int)nearbyintf((wx - c0) / resf + half), iy = (int)nearbyintf((wy - c1) / resf + half);
        float r = sqrtf(x * x + y * y + z * z), s = sn * r * r;
        lin[u] = ok && ix >= 0 && ix < n && iy >= 0 && iy < n ? iy * n + ix : -1;
        rz[u] = wz; rv[u] = s * s + 1e-6f;
        cnt += ok;
    }
    return cnt;
}

static int cpu_update(emap *m, const emap_pose *p, emap_out *o)
{
    cpu *C = m->impl;
    const emap_cfg *c = &m->c;
    const int n = c->n, nn = n * n, W = c->W, H = c->H, T = C->T;
    double t0 = emap_now_ms(), ts[5] = {0};
    int dx, dy;
    emap_scroll(m, p, &dx, &dy);
    const float *ho = C->h[C->cur], *vo = C->v[C->cur];
    float *hn = C->h[C->cur ^ 1], *vn = C->v[C->cur ^ 1];
    float P[12];
    memcpy(P, p->cam_R, 9 * 4); memcpy(P + 9, p->cam_t, 3 * 4);
    const float iv = c->init_var, tv = c->time_var, fb = p->fallback;
    const int kf = m->kf / 2, ke = m->ke / 2, noff = m->noff;
    const short *off = m->off;
    const int vis = c->vis, mean = c->fuse_mean;
    const float vvar = c->vis_var, fk = c->fuse_k, outk = c->outlier, ovar = c->outlier_var;
    double tvis = 0.0;
    for (int t = 0; t < T; t++) C->vrays[t] = C->vpen[t] = 0;
    const int pchk = getenv("EMAP_CPUS") != NULL;
#pragma omp parallel num_threads(T)
    {
        const int t = omp_get_thread_num();
        if (pchk) check_omp(t);
        /* points: image rows [r0, r1) into this thread's cell arrays */
        int r0 = H * t / T, r1 = H * (t + 1) / T, cnt = 0;
        float *zk = C->zk + (size_t)t * nn, *vk = C->vk + (size_t)t * nn;
        int *lin = C->lin + (size_t)t * W;
        float *rz = C->rz + (size_t)t * W, *rv = C->rv + (size_t)t * W;
        float *zs = mean ? C->zs + (size_t)t * nn : NULL, *zc = mean ? C->zc + (size_t)t * nn : NULL, *zq = mean ? C->zq + (size_t)t * nn : NULL;
        for (int v = r0; v < r1; v++) {
            const int rc = row_points(m, P, C->depth + (size_t)v * W, m->yr[v], lin, rz, rv);
            cnt += rc;
            if (vis) C->rowcnt[v] = rc;
            for (int u = 0; u < W; u++) {
                int l = lin[u];
                if (l < 0) continue;
                if (rz[u] > zk[l]) zk[l] = rz[u];
                if (rv[u] < vk[l]) vk[l] = rv[u];
                if (mean) { zs[l] += rz[u]; zc[l] += 1.0f; zq[l] += rz[u] * rz[u]; }
            }
        }
        C->npts[t] = cnt;
#pragma omp barrier
        if (vis) {
            /* visibility cleanup: hit mask, ordinals of the rows' first valid pixels, rays (emap_vis.c) */
#pragma omp master
            tvis = emap_now_ms();
#pragma omp single
            {
                int g = 0;
                for (int v = 0; v < H; v++) { C->rowst[v] = g; g += C->rowcnt[v]; }
            }
#pragma omp for schedule(static)
            for (int i = 0; i < nn; i++) {
                unsigned char hm = 0;
                for (int k = 0; k < T; k++) hm |= C->zk[(size_t)k * nn + i] > -1e8f;
                C->hitm[i] = hm;
            }
#pragma omp for schedule(static)
            for (int v = 0; v < H; v++)
                C->vrays[t] += emap_vis_row(m, P, C->depth + (size_t)v * W, v, C->rowst[v], dx, dy, ho, vo, C->hitm, C->pen, &C->vpen[t]);
#pragma omp master
            tvis = emap_now_ms() - tvis;
        }
#pragma omp master
        ts[0] = emap_now_ms();
        /* fuse (with the scroll as a gather from the previous grid), reset the cell arrays */
#pragma omp for schedule(static)
        for (int iy = 0; iy < n; iy++) {
            const int sy = iy + dy, syw = ((sy % n) + n) % n, yin = sy >= 0 && sy < n;
            int sx = dx, sxw = ((dx % n) + n) % n;
            for (int ix = 0; ix < n; ix++) {
                const int i = iy * n + ix, src = syw * n + sxw;
                float h = ho[src], var = yin && (unsigned)sx < (unsigned)n ? vo[src] : iv;
                float z = ZNONE, mv = VNONE;
                for (int k = 0; k < T; k++) {
                    float *a = C->zk + (size_t)k * nn + i, *b = C->vk + (size_t)k * nn + i;
                    z = fmaxf_(z, *a); mv = fminf_(mv, *b); *a = ZNONE; *b = VNONE;
                }
                if (vis) { const int pc = C->pen[i]; if (pc) { var = var + vvar * (float)pc; C->pen[i] = 0; } }
                if (z > -1e8f) {
                    float zf = z;
                    if (mean) {
                        float a = 0.0f, b = 0.0f, q = 0.0f;
                        for (int k = 0; k < T; k++) {
                            const size_t j = (size_t)k * nn + i;
                            a += C->zs[j]; b += C->zc[j]; q += C->zq[j]; C->zs[j] = C->zc[j] = C->zq[j] = 0.0f;
                        }
                        zf = a / b;
                        if (fk > 0.0f) {
                            float d = q / b - zf * zf;
                            float sd = sqrtf(d > 0.0f ? d : 0.0f), u = zf + fk * sd;
                            zf = z < u ? z : u;
                        }
                    }
                    if (outk > 0.0f && var < 0.5f && fabsf(zf - h) > outk * sqrtf(var + mv)) {
                        var = var + ovar;
                    } else {
                        float K = var / (var + mv);
                        h = h + K * (zf - h);
                        var = (1.0f - K) * var;
                    }
                }
                var = var + tv;
                hn[i] = h; vn[i] = var; C->valid[i] = var < 0.5f;
                sx++; if (++sxw == n) sxw = 0;
            }
        }
#pragma omp master
        ts[1] = emap_now_ms();
        /* fill: integral image of valid (rows, then columns), then the nearest-valid search where the box has one */
        const int n1 = n + 1, R = c->fill_r;
#pragma omp for schedule(static)
        for (int iy = 0; iy < n; iy++) {
            int a = 0, *r = C->sat + (iy + 1) * n1;
            r[0] = 0;
            for (int ix = 0; ix < n; ix++) { a += C->valid[iy * n + ix]; r[ix + 1] = a; }
        }
#pragma omp for schedule(static)
        for (int ix = 1; ix <= n; ix++)
            for (int iy = 1; iy <= n; iy++) C->sat[iy * n1 + ix] += C->sat[(iy - 1) * n1 + ix];
#pragma omp for schedule(static)
        for (int iy = 0; iy < n; iy++)
            for (int ix = 0; ix < n; ix++) {
                const int i = iy * n + ix;
                if (C->valid[i]) { C->filled[i] = hn[i]; continue; }
                float v = fb;
                const int y0 = iy - R < 0 ? 0 : iy - R, y1 = iy + R + 1 > n ? n : iy + R + 1;
                const int x0 = ix - R < 0 ? 0 : ix - R, x1 = ix + R + 1 > n ? n : ix + R + 1;
                const int *S = C->sat;
                if (S[y1 * n1 + x1] - S[y0 * n1 + x1] - S[y1 * n1 + x0] + S[y0 * n1 + x0] == 0) { C->filled[i] = v; continue; }
                for (int k = 0; k < noff; k++) {
                    int y = iy + off[2 * k], x = ix + off[2 * k + 1];
                    if ((unsigned)y < (unsigned)n && (unsigned)x < (unsigned)n && C->valid[y * n + x]) { v = hn[y * n + x]; break; }
                }
                C->filled[i] = v;
            }
#pragma omp master
        ts[2] = emap_now_ms();
        /* maps: separable windows, rows then columns (clamped = SAME padding with +-inf) */
#ifdef EMAP_RVV
        /* k1-envelope: the same windows with the cell index innermost (vectorisable); every cell's max / min runs over
         * the same elements in the same order as below, so the maps are bit-identical */
#pragma omp for schedule(static)
        for (int iy = 0; iy < n; iy++) {
            const float *f = C->filled + iy * n;
            float *A = C->t0 + iy * n, *Bm = C->t1 + iy * n, *Dm = C->t2 + iy * n;
            for (int ix = 0; ix < n; ix++) { A[ix] = -INFINITY; Bm[ix] = -INFINITY; Dm[ix] = INFINITY; }
            for (int dx = -kf; dx <= kf; dx++) {
                const int i0 = dx < 0 ? -dx : 0, i1 = dx > 0 ? n - dx : n;
                for (int ix = i0; ix < i1; ix++) A[ix] = fmaxf_(A[ix], f[ix + dx]);
            }
            for (int dx = -ke; dx <= ke; dx++) {
                const int i0 = dx < 0 ? -dx : 0, i1 = dx > 0 ? n - dx : n;
                for (int ix = i0; ix < i1; ix++) { Bm[ix] = fmaxf_(Bm[ix], f[ix + dx]); Dm[ix] = fminf_(Dm[ix], f[ix + dx]); }
            }
        }
#pragma omp for schedule(static)
        for (int iy = 0; iy < n; iy++) {
            int y0 = iy - kf < 0 ? 0 : iy - kf, y1 = iy + kf >= n ? n - 1 : iy + kf;
            int e0 = iy - ke < 0 ? 0 : iy - ke, e1 = iy + ke >= n ? n - 1 : iy + ke;
            float a[n], b[n], d[n];
            for (int ix = 0; ix < n; ix++) { a[ix] = -INFINITY; b[ix] = -INFINITY; d[ix] = INFINITY; }
            for (int y = y0; y <= y1; y++) { const float *t = C->t0 + y * n; for (int ix = 0; ix < n; ix++) a[ix] = fmaxf_(a[ix], t[ix]); }
            for (int y = e0; y <= e1; y++) {
                const float *t1 = C->t1 + y * n, *t2 = C->t2 + y * n;
                for (int ix = 0; ix < n; ix++) { b[ix] = fmaxf_(b[ix], t1[ix]); d[ix] = fminf_(d[ix], t2[ix]); }
            }
            for (int ix = 0; ix < n; ix++) {
                const int i = iy * n + ix;
                float edge = (b[ix] - d[ix]) > 0.04f ? 1.0f : 0.0f, hole = C->filled[i] < a[ix] - 0.15f ? 2.0f : 0.0f;
                C->fmax[i] = a[ix]; C->cost[i] = edge > hole ? edge : hole;
            }
        }
#else
#pragma omp for schedule(static)
        for (int iy = 0; iy < n; iy++) {
            const float *f = C->filled + iy * n;
            for (int ix = 0; ix < n; ix++) {
                float a = -INFINITY, b = -INFINITY, d = INFINITY;
                int x0 = ix - kf < 0 ? 0 : ix - kf, x1 = ix + kf >= n ? n - 1 : ix + kf;
                for (int x = x0; x <= x1; x++) a = fmaxf_(a, f[x]);
                x0 = ix - ke < 0 ? 0 : ix - ke; x1 = ix + ke >= n ? n - 1 : ix + ke;
                for (int x = x0; x <= x1; x++) { b = fmaxf_(b, f[x]); d = fminf_(d, f[x]); }
                C->t0[iy * n + ix] = a; C->t1[iy * n + ix] = b; C->t2[iy * n + ix] = d;
            }
        }
#pragma omp for schedule(static)
        for (int iy = 0; iy < n; iy++) {
            int y0 = iy - kf < 0 ? 0 : iy - kf, y1 = iy + kf >= n ? n - 1 : iy + kf;
            int e0 = iy - ke < 0 ? 0 : iy - ke, e1 = iy + ke >= n ? n - 1 : iy + ke;
            for (int ix = 0; ix < n; ix++) {
                float a = -INFINITY, b = -INFINITY, d = INFINITY;
                for (int y = y0; y <= y1; y++) a = fmaxf_(a, C->t0[y * n + ix]);
                for (int y = e0; y <= e1; y++) { b = fmaxf_(b, C->t1[y * n + ix]); d = fminf_(d, C->t2[y * n + ix]); }
                const int i = iy * n + ix;
                float edge = (b - d) > 0.04f ? 1.0f : 0.0f, hole = C->filled[i] < a - 0.15f ? 2.0f : 0.0f;
                C->fmax[i] = a; C->cost[i] = edge > hole ? edge : hole;
            }
        }
#endif
    }
    C->cur ^= 1;
    double t4 = emap_now_ms();
    int np = 0;
    for (int t = 0; t < T; t++) np += C->npts[t];
    o->vis_rays = o->vis_pen = 0;
    for (int t = 0; t < T; t++) { o->vis_rays += C->vrays[t]; o->vis_pen += C->vpen[t]; }
    o->t_vis_ms = tvis;
    o->filled = C->filled; o->fmax = C->fmax; o->cost = C->cost;
    o->cx = m->cx; o->cy = m->cy; o->npts = np;
    o->t_ms[0] = ts[0] - t0; o->t_ms[1] = ts[1] - ts[0]; o->t_ms[2] = ts[2] - ts[1]; o->t_ms[3] = t4 - ts[2]; o->t_ms[4] = t4 - t0;
    return 0;
}

static int cpu_state(emap *m, float *h, float *v)
{
    cpu *C = m->impl;
    size_t b = sizeof(float) * (size_t)m->c.n * m->c.n;
    if (h) memcpy(h, C->h[C->cur], b);
    if (v) memcpy(v, C->v[C->cur], b);
    return 0;
}
static float *cpu_depth(emap *m) { return ((cpu *)m->impl)->depth; }
static void cpu_close(emap *m)
{
    cpu *C = m->impl;
    free(C->depth); free(C->h[0]); free(C->h[1]); free(C->v[0]); free(C->v[1]); free(C->zk); free(C->vk);
    free(C->filled); free(C->fmax); free(C->cost); free(C->t0); free(C->t1); free(C->t2); free(C->valid); free(C->sat);
    free(C->lin); free(C->rz); free(C->rv);
    free(C->rowcnt); free(C->rowst); free(C->pen); free(C->hitm); free(C->zs); free(C->zc); free(C->zq); free(C);
    emap_common_free(m); free(m);
}

static void *al(size_t b) { void *p = NULL; if (posix_memalign(&p, 64, b ? b : 64)) return NULL; return p; }

emap *emap_cpu_open(const emap_cfg *c)
{
    emap *m = calloc(1, sizeof *m);
    cpu *C = calloc(1, sizeof *C);
    emap_common_init(m, c);
    const size_t nn = (size_t)c->n * c->n;
    C->T = c->threads < 1 ? 1 : c->threads > 64 ? 64 : c->threads;
    C->depth = al(sizeof(float) * (size_t)c->W * c->H);
    for (int k = 0; k < 2; k++) {
        C->h[k] = al(4 * nn); C->v[k] = al(4 * nn);
        memset(C->h[k], 0, 4 * nn);
        for (size_t i = 0; i < nn; i++) C->v[k][i] = c->init_var;
    }
    C->zk = al(4 * nn * C->T); C->vk = al(4 * nn * C->T);
    for (size_t i = 0; i < nn * C->T; i++) { C->zk[i] = ZNONE; C->vk[i] = VNONE; }
    C->filled = al(4 * nn); C->fmax = al(4 * nn); C->cost = al(4 * nn);
    C->t0 = al(4 * nn); C->t1 = al(4 * nn); C->t2 = al(4 * nn); C->valid = al(nn);
    C->sat = al(sizeof(int) * (size_t)(c->n + 1) * (c->n + 1));
    memset(C->sat, 0, sizeof(int) * (size_t)(c->n + 1) * (c->n + 1));
    C->lin = al(sizeof(int) * (size_t)c->W * C->T); C->rz = al(4 * (size_t)c->W * C->T); C->rv = al(4 * (size_t)c->W * C->T);
    if (c->vis) {
        C->rowcnt = al(sizeof(int) * (size_t)c->H); C->rowst = al(sizeof(int) * (size_t)c->H);
        C->pen = al(sizeof(int) * nn); memset(C->pen, 0, sizeof(int) * nn); C->hitm = al(nn);
    }
    if (c->fuse_mean) {
        C->zs = al(4 * nn * C->T); C->zc = al(4 * nn * C->T); C->zq = al(4 * nn * C->T);
        memset(C->zs, 0, 4 * nn * C->T); memset(C->zc, 0, 4 * nn * C->T); memset(C->zq, 0, 4 * nn * C->T);
    }
    if (getenv("EMAP_CPUS")) {
#pragma omp parallel num_threads(C->T)
        place_omp(omp_get_thread_num());          /* a region with no vector code: the threads place themselves */
    }
    m->impl = C; m->update = cpu_update; m->state = cpu_state; m->depth = cpu_depth; m->close = cpu_close;
    return m;
}
