/* gmpc_cpu.c: CPU backend of gmpc: the same model source (gmpc_model.h) with V = 4 x float (GMPC_VEC, NEON on aarch64),
 * four samples per vector (k1-envelope: -DGMPC_VL=8 = eight, opt-in, generic-vector / RVV builds only), samples split over cfg->cpu_threads threads (the caller's thread is thread 0), spin barriers
 * between the rollouts and the update (single-threaded, double accumulation). Env: GMPC_CPU_PIN=c0,c1,.. (pin threads). */
#define _GNU_SOURCE
#include <pthread.h>
#include <math.h>
#include <sched.h>
#include <stdatomic.h>
#include <limits.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gmpc_model.h"
#include "gmpc_int.h"
#include "../../k3_place.h"

#ifndef GMPC_VEC
#error gmpc_cpu.c needs -DGMPC_VEC
#endif

typedef struct cpu cpu;
typedef struct { cpu *C; int id; pthread_t th; } worker;
struct cpu {
    struct gmpc *g;
    int nt;
    worker w[16];
    atomic_int go, done, quit;      /* go: generation of the current job; done: workers finished it */
    /* current job */
    const gmpc_input *in;
    float P[GMPC_NP];
    float *maps;                    /* n x n x 4 */
    float *Ys, *rew, *traj, *Yb;
    int it;
    gmpc_par_fn par;                /* vq-integ: external fork-join (the XPU-RT walker's team) instead of the workers */
    void *pctx;
    double cw[17];                  /* idle-opt: cumulative share boundaries of the workers (GMPC_CPU_W), cw[nt] = 1 */
    double wt[16], wmax[16], wlast[16];        /* idle-opt: per-worker time in run_part (sum, max) over parts, GMPC_CPU_TIMES=1 */
    long wn[16];
    int ga, gb;                     /* idle-opt split: this iteration's group range (default 0, all groups) */
    long spin_ns;                   /* GMPC_CPU_SPIN_US: workers spin this long for the next job, then sleep on a futex
                                       (< 0, the default: spin forever, as before) */
    atomic_int nsleep;
};

/* ---- maps (dial_go1._maps + np.gradient), host side: n x n x 8 = height, d/dx, d/dy, cost | filled, 0, 0, 0 */
static void make_maps(const float *patch, int n, float res, float *out)
{
    int kf = (int)lround(0.20 / res) | 1, ke = (int)lround(0.06 / res) | 1;
    if (kf < 3) kf = 3;
    if (ke < 3) ke = 3;
    kf /= 2; ke /= 2;
    for (int iy = 0; iy < n; iy++)
        for (int ix = 0; ix < n; ix++) {
            float mx = -1e30f, emx = -1e30f, emn = 1e30f;
            for (int dy = -kf; dy <= kf; dy++)
                for (int dx = -kf; dx <= kf; dx++) {
                    int y = iy + dy < 0 ? 0 : (iy + dy > n - 1 ? n - 1 : iy + dy), x = ix + dx < 0 ? 0 : (ix + dx > n - 1 ? n - 1 : ix + dx);
                    float h = patch[y * n + x];
                    if (h > mx) mx = h;
                    if (dy >= -ke && dy <= ke && dx >= -ke && dx <= ke) { if (h > emx) emx = h; if (h < emn) emn = h; }
                }
            float h = patch[iy * n + ix];
            float edge = (emx - emn) > 0.04f ? 1.0f : 0.0f, hole = h < mx - 0.15f ? 2.0f : 0.0f;
            int x0 = ix > 0 ? ix - 1 : 0, x1 = ix < n - 1 ? ix + 1 : n - 1, y0 = iy > 0 ? iy - 1 : 0, y1 = iy < n - 1 ? iy + 1 : n - 1;
            float *o = out + 8 * (iy * n + ix);
            o[0] = h;
            o[1] = (patch[iy * n + x1] - patch[iy * n + x0]) / ((x1 - x0) * res);
            o[2] = (patch[y1 * n + ix] - patch[y0 * n + ix]) / ((y1 - y0) * res);
            o[3] = edge > hole ? edge : hole;
            o[4] = mx; o[5] = o[6] = o[7] = 0;
        }
}

#ifdef GMPC_PROF
/* k1-opt2 profiling build: per-section rdtime ticks of fo_group, summed over every call of every thread (racy sums are
 * fine for a one-thread profile run); printed at close */
static unsigned long prof_t[12];
static const char *prof_n[12] = {"init", "target", "frame", "phase1", "solve", "phase2", "integ", "reward", "traj", "", "", ""};
static inline unsigned long prof_now(void) { unsigned long t; __asm__ volatile("rdtime %0" : "=r"(t)); return t; }
#define PROF_T0 unsigned long pt_ = prof_now(), pt2_
#define PROF(i) (pt2_ = prof_now(), prof_t[i] += pt2_ - pt_, pt_ = pt2_)
#else
#define PROF_T0
#define PROF(i) ((void)0)
#endif
/* ---- one group of 4 samples */
static void fo_group(cpu *C, int n0)
{
    struct gmpc *g = C->g;
    const float *P = C->P;
    int K = g->HN + 1, NK = K * 12, H = g->H, N = g->N, nsub = g->c.nsub;
    const float *x0 = C->in->state;
    V Y[GMPC_MAXHN + 1][12];
    PROF_T0;
    for (int l = 0; l < VLANES; l++) {
        int n = n0 + l < N ? n0 + l : N;
        for (int j = 0; j < K; j++)
            for (int i = 0; i < 12; i++) {
                int idx = j * 12 + i;
                float y = C->Yb[idx];
                if (j > 0 && n < N) y += g->sig[C->it * K + j] * gm_normal(C->in->seed, (unsigned)C->it, (unsigned)n, (unsigned)idx);
                y = y < -1 ? -1 : (y > 1 ? 1 : y);
                Y[j][i][l] = y;
                if (n0 + l <= N) C->Ys[(size_t)(n0 + l) * NK + idx] = y;
            }
    }
    Base B;
    V q[12], qd[12];
    for (int i = 0; i < 3; i++) { B.p[i] = VS(x0[i]); B.v[i] = VS(x0[19 + i]); B.w[i] = VS(x0[22 + i]); }
    for (int i = 0; i < 4; i++) B.q[i] = VS(x0[3 + i]);
    for (int i = 0; i < 12; i++) { q[i] = VS(x0[7 + i]); qd[i] = VS(x0[25 + i]); }
    V dts = VS(P[GP_DT] / nsub), racc = VS(0), eacc = VS(0);
    const float *Bf = g->Bf;
    const int en = P[GP_WTAU] > 0 || P[GP_WPOS] > 0;      /* gmpc-efficient energy term (off: the default path is unchanged) */
    for (int k = 0; k < H; k++) {
        V tgt[12];
        for (int i = 0; i < 12; i++) {
            V a = VS(0);
            for (int j = 0; j < K; j++) a += Bf[k * K + j] * Y[j][i];
            tgt[i] = fo_target(P, i % 3, a);
        }
        PROF(1);
        for (int s = 0; s < nsub; s++) {
            if (en) eacc += fo_energy(P, tgt, q, qd);
            V R[9], v0[6], IA[21], pA[6], a0[6], qdd[12];
            LegW W[4];
            fo_base_frame(&B, R, v0);
            fo_trunk_init(v0, IA, pA);
            PROF(2);
            for (int L = 0; L < 4; L++) {
                V IAo[21], pAo[6];
                fo_leg_phase1(L, P, C->maps, R, B.p, v0, q + 3 * L, qd + 3 * L, tgt + 3 * L, dts, &W[L], IAo, pAo);
                for (int i = 0; i < 21; i++) IA[i] += IAo[i];
                for (int i = 0; i < 6; i++) pA[i] += pAo[i];
            }
            PROF(3);
            fo_trunk_solve(IA, pA, a0);
            PROF(4);
            for (int L = 0; L < 4; L++) fo_leg_phase2(L, &W[L], a0, qdd + 3 * L);
            PROF(5);
            fo_base_integrate(&B, R, v0 + 3, a0, dts);
            for (int i = 0; i < 12; i++) { qd[i] += dts * qdd[i]; q[i] += dts * qd[i]; }
            PROF(6);
        }
        V R[9];
        quat2mat(B.q, R);
        V t = VS(P[GP_T0] + (k + 1) * P[GP_DT]);
        if (P[GP_COSTV1] > 0) racc += fo_reward_v1(P, C->maps, C->maps + 4, &B, q, t);
        else {
            V rb = fo_reward_base(P, C->maps + 4, &B), rl = VS(0);
            for (int L = 0; L < 4; L++) {
                V foot[3];
                fo_foot_world(L, R, B.p, q + 3 * L, foot);
                rl += fo_reward_leg(L, P, C->maps, foot, t);
            }
            racc += rl + rb;
        }
        PROF(7);
        if (en) { racc -= eacc * VS(1.0f / nsub); eacc = VS(0); }
        if (C->traj && n0 <= N && N < n0 + VLANES) {
            int l = N - n0;
            float *o = C->traj + k * 37;
            for (int i = 0; i < 3; i++) { o[i] = B.p[i][l]; o[19 + i] = B.v[i][l]; o[22 + i] = B.w[i][l]; }
            for (int i = 0; i < 4; i++) o[3 + i] = B.q[i][l];
            for (int i = 0; i < 12; i++) { o[7 + i] = q[i][l]; o[25 + i] = qd[i][l]; }
        }
        PROF(8);
    }
    for (int l = 0; l < VLANES; l++) if (n0 + l <= N) C->rew[n0 + l] = racc[l] / H;
}

#ifdef GMPC_GENRVV
/* k1-opt2: fo_group on the generated straight-line RVV blocks (gmpc_genrvv.h, tools/gen/trace_rvv.cc): the same model,
 * substep and reward order; values in registers between the blocks' loads and stores. Plans agree with fo_group to the
 * fp32 floor (GCC contracts different multiply-add pairs). */
#include "gmpc_genrvv.h"
#ifdef GMPC_VNOISE
static inline vuint32m1_t vn_hash(vuint32m1_t x)      /* gm_hash on eight lanes (exact) */
{
    x = __riscv_vxor_vv_u32m1(x, __riscv_vsrl_vx_u32m1(x, 16, 8), 8); x = __riscv_vmul_vx_u32m1(x, 0x7feb352du, 8);
    x = __riscv_vxor_vv_u32m1(x, __riscv_vsrl_vx_u32m1(x, 15, 8), 8); x = __riscv_vmul_vx_u32m1(x, 0x846ca68bu, 8);
    return __riscv_vxor_vv_u32m1(x, __riscv_vsrl_vx_u32m1(x, 16, 8), 8);
}
static inline V vn_log(V x)       /* natural log for x in (0, 1]: x = 2^e m, m in [sqrt(1/2), sqrt(2)), 2 atanh((m-1)/(m+1)) */
{
    vuint32m1_t b = __riscv_vreinterpret_v_f32m1_u32m1(x);
    vint32m1_t e = __riscv_vsub_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(__riscv_vsrl_vx_u32m1(b, 23, 8)), 127, 8);
    V m = __riscv_vreinterpret_v_u32m1_f32m1(__riscv_vor_vx_u32m1(__riscv_vand_vx_u32m1(b, 0x7fffffu, 8), 0x3f800000u, 8));
    vbool32_t big = __riscv_vmfgt_vf_f32m1_b32(m, 1.41421356f, 8);
    m = __riscv_vfmul_vf_f32m1_mu(big, m, m, 0.5f, 8);
    e = __riscv_vadd_vx_i32m1_mu(big, e, e, 1, 8);
    V s = (m - 1.0f) / (m + 1.0f), s2 = s * s;
    V pl = s * 2.0f * (1.0f + s2 * (1.0f / 3 + s2 * (1.0f / 5 + s2 * (1.0f / 7 + s2 * (1.0f / 9 + s2 * (1.0f / 11))))));
    V ef = __riscv_vfcvt_f_x_v_f32m1(e, 8);
    return ef * 0.693145752f + (ef * 1.42860677e-06f + pl);
}
static inline V vn_cos2pi(V t)    /* cos(2 pi t), t in [0, 1): quadrant k = floor(4t) (exact), cos / sin of (pi/2) r around pi/4 */
{
    V q = t * 4.0f;
    vint32m1_t k = __riscv_vfcvt_rtz_x_f_v_i32m1(q, 8);
    V kf = __riscv_vfcvt_f_x_v_f32m1(k, 8);
    V r = q - kf;
    V b = r * 1.57079633f - 0.785398163f, b2 = b * b;
    V sb = b * (1.0f + b2 * (-1.0f / 6 + b2 * (1.0f / 120 + b2 * (-1.0f / 5040 + b2 * (1.0f / 362880)))));
    V cb = 1.0f + b2 * (-0.5f + b2 * (1.0f / 24 + b2 * (-1.0f / 720 + b2 * (1.0f / 40320 + b2 * (-1.0f / 3628800)))));
    V ca = (cb - sb) * 0.707106781f, sa = (sb + cb) * 0.707106781f;      /* cos, sin of (pi/2) r */
    vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(k, 1, 8), 0, 8);
    V v = __riscv_vmerge_vvm_f32m1(ca, sa, odd, 8);                       /* k even: cos, odd: sin */
    vbool32_t neg = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(__riscv_vadd_vx_i32m1(k, 1, 8), 2, 8), 0, 8);   /* k = 1, 2 */
    return __riscv_vfneg_v_f32m1_mu(neg, v, v, 8);
}
#endif
static void fo_group_gen(cpu *C, int n0)
{
    struct gmpc *g = C->g;
    const float *P = C->P;
    int K = g->HN + 1, NK = K * 12, H = g->H, N = g->N, nsub = g->c.nsub;
    const float *x0 = C->in->state;
    V Y[GMPC_MAXHN + 1][12];
    PROF_T0;
#ifdef GMPC_VNOISE
    /* opt-in (k1-opt2): the same counter hash on eight lanes (exact), Box-Muller with vector log / cos polynomials (~1-2 ulp,
     * not glibc's bits: a different noise stream from gm_normal, same distribution) */
    {
        unsigned key = gm_hash(C->in->seed ^ gm_hash((unsigned)C->it * 0x9e3779b9u + 0x632be5abu));
        vuint32m1_t nv = __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(8), (unsigned)n0, 8);
        vbool32_t noisy = __riscv_vmsltu_vx_u32m1_b32(nv, (unsigned)N, 8);
        vuint32m1_t cb = vn_hash(__riscv_vxor_vx_u32m1(__riscv_vmul_vx_u32m1(nv, 0x85ebca6bu, 8), key, 8));
        for (int j = 0; j < K; j++)
            for (int i = 0; i < 12; i++) {
                int idx = j * 12 + i;
                V y = VS(C->Yb[idx]);
                if (j > 0) {
                    vuint32m1_t c = __riscv_vadd_vx_u32m1(cb, (unsigned)idx * 2u, 8);
                    vuint32m1_t h1 = vn_hash(__riscv_vxor_vx_u32m1(c, key, 8)), h2 = vn_hash(__riscv_vxor_vx_u32m1(__riscv_vadd_vx_u32m1(c, 1u, 8), key * 0xc2b2ae35u, 8));
                    V f1 = __riscv_vfcvt_f_xu_v_f32m1(__riscv_vsrl_vx_u32m1(h1, 8, 8), 8), f2 = __riscv_vfcvt_f_xu_v_f32m1(__riscv_vsrl_vx_u32m1(h2, 8, 8), 8);
                    V u1 = (f1 + 0.5f) * (1.0f / 16777216.0f), u2 = f2 * (1.0f / 16777216.0f);
                    V lg = vn_log(u1), rr = __riscv_vfsqrt_v_f32m1(lg * -2.0f, 8), z = rr * vn_cos2pi(u2);
                    y = __riscv_vmerge_vvm_f32m1(y, __riscv_vfmacc_vf_f32m1(y, g->sig[C->it * K + j], z, 8), noisy, 8);
                }
                y = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(y, -1.0f, 8), 1.0f, 8);
                Y[j][i] = y;
                for (int l = 0; l < VLANES; l++) if (n0 + l <= N) C->Ys[(size_t)(n0 + l) * NK + idx] = y[l];
            }
    }
#else
    for (int l = 0; l < VLANES; l++) {
        int n = n0 + l < N ? n0 + l : N;
        for (int j = 0; j < K; j++)
            for (int i = 0; i < 12; i++) {
                int idx = j * 12 + i;
                float y = C->Yb[idx];
                if (j > 0 && n < N) y += g->sig[C->it * K + j] * gm_normal(C->in->seed, (unsigned)C->it, (unsigned)n, (unsigned)idx);
                y = y < -1 ? -1 : (y > 1 ? 1 : y);
                Y[j][i][l] = y;
                if (n0 + l <= N) C->Ys[(size_t)(n0 + l) * NK + idx] = y;
            }
    }
#endif
    PROF(0);
    V B[13], q[12], qd[12];       /* Base as gen_*: p 0-2, q 3-6, v 7-9, w 10-12 */
    for (int i = 0; i < 3; i++) { B[i] = VS(x0[i]); B[7 + i] = VS(x0[19 + i]); B[10 + i] = VS(x0[22 + i]); }
    for (int i = 0; i < 4; i++) B[3 + i] = VS(x0[3 + i]);
    for (int i = 0; i < 12; i++) { q[i] = VS(x0[7 + i]); qd[i] = VS(x0[25 + i]); }
    const float dts = P[GP_DT] / nsub;
    const float *Bf = g->Bf, *mapa = C->maps, *mapb = C->maps + 4;
    static const float SXL[4] = {1, 1, -1, -1}, SYL[4] = {1, -1, 1, -1};
    V racc = VS(0);
    for (int k = 0; k < H; k++) {
        V tgt[12];
        for (int i = 0; i < 12; i++) {
            V a = VS(0);
            for (int j = 0; j < K; j++) a += Bf[k * K + j] * Y[j][i];
            /* fo_target on masks: a = VMIN(VMAX(a, -1), 1) = VSEL(a > -1, a, -1), VSEL(. < 1, ., 1); lo + (a + 1) 0.5 (hi - lo) */
            a = __riscv_vfmerge_vfm_f32m1(a, -1.0f, __riscv_vmnot_m_b32(__riscv_vmfgt_vf_f32m1_b32(a, -1.0f, 8), 8), 8);
            a = __riscv_vfmerge_vfm_f32m1(a, 1.0f, __riscv_vmnot_m_b32(__riscv_vmflt_vf_f32m1_b32(a, 1.0f, 8), 8), 8);
            int kk = i % 3;
            float lo = kk == 0 ? P[GP_JLO0] : (kk == 1 ? P[GP_JLO1] : P[GP_JLO2]), hi = kk == 0 ? P[GP_JHI0] : (kk == 1 ? P[GP_JHI1] : P[GP_JHI2]);
            tgt[i] = VS(lo) + (a + VS(1)) * VS(0.5) * VS(hi - lo);
        }
        PROF(1);
        for (int s = 0; s < nsub; s++) {
            V R[9], v0[6], IA[21], pA[6], W[4][48];
            gen_pre(B, R, v0, IA, pA);
            PROF(2);
            for (int L = 0; L < 4; L++)
                gen_p1(P, mapa, SXL[L], SYL[L], dts, R, B, v0, q + 3 * L, qd + 3 * L, tgt + 3 * L, W[L], IA, pA);
            PROF(3);
            gen_post(dts, B, R, v0, IA, pA, W[0], W[1], W[2], W[3], q, qd);
            PROF(6);
        }
        const float t = P[GP_T0] + (k + 1) * P[GP_DT];
        V r;
        if (P[GP_COSTV1] > 0) gen_rw1(P, mapa, mapb, t, B, q, &r);
        else gen_rw0(P, mapa, mapb, t, B, q, &r);
        racc += r;
        PROF(7);
        if (C->traj && n0 <= N && N < n0 + VLANES) {
            int l = N - n0;
            float *o = C->traj + k * 37;
            for (int i = 0; i < 3; i++) { o[i] = B[i][l]; o[19 + i] = B[7 + i][l]; o[22 + i] = B[10 + i][l]; }
            for (int i = 0; i < 4; i++) o[3 + i] = B[3 + i][l];
            for (int i = 0; i < 12; i++) { o[7 + i] = q[i][l]; o[25 + i] = qd[i][l]; }
        }
        PROF(8);
    }
    for (int l = 0; l < VLANES; l++) if (n0 + l <= N) C->rew[n0 + l] = racc[l] / H;
}
#define fo_group fo_group_gen
#endif

static void srbd_group(cpu *C, int n0)
{
    struct gmpc *g = C->g;
    const float *P = C->P;
    int K = g->HN + 1, NK = K * 12, H = g->H, N = g->N;
    const float *x0 = C->in->state;
    V Y[GMPC_MAXHN + 1][12];
    for (int l = 0; l < VLANES; l++) {
        int n = n0 + l < N ? n0 + l : N;
        for (int j = 0; j < K; j++)
            for (int i = 0; i < 12; i++) {
                int idx = j * 12 + i;
                float y = C->Yb[idx];
                if (j > 0 && n < N) y += g->sig[C->it * K + j] * gm_normal(C->in->seed, (unsigned)C->it, (unsigned)n, (unsigned)idx);
                Y[j][i][l] = y;
                if (n0 + l <= N) C->Ys[(size_t)(n0 + l) * NK + idx] = y;
            }
    }
    Srb S;
    for (int i = 0; i < 3; i++) { S.p[i] = VS(x0[i]); S.v[i] = VS(x0[7 + i]); S.w[i] = VS(x0[10 + i]); }
    for (int i = 0; i < 4; i++) S.q[i] = VS(x0[3 + i]);
    V racc = VS(0);
    for (int k = 0; k < H; k++) {
        V f[12];
        for (int i = 0; i < 12; i++) {
            V a = VS(0);
            for (int j = 0; j < K; j++) a += g->Bf[k * K + j] * Y[j][i];
            f[i] = a;
        }
        for (int i = 0; i < 4; i++) srbd_clip(P, f + 3 * i, VS(C->in->contact[4 * k + i]));
        V pv[12];
        for (int i = 0; i < 12; i++) pv[i] = VS(C->in->feet[12 * k + i]);
        srbd_step(P, &S, f, pv, VS(P[GP_DT]));
        racc += srbd_reward(P, &S, f);
        if (C->traj && n0 <= N && N < n0 + VLANES) {
            int l = N - n0;
            float *o = C->traj + k * 13;
            for (int i = 0; i < 3; i++) { o[i] = S.p[i][l]; o[7 + i] = S.v[i][l]; o[10 + i] = S.w[i][l]; }
            for (int i = 0; i < 4; i++) o[3 + i] = S.q[i][l];
        }
    }
    for (int l = 0; l < VLANES; l++) if (n0 + l <= N) C->rew[n0 + l] = racc[l] / H;
}

/* idle-opt (heterogeneous sharding): worker id runs groups [ng * cw[id], ng * cw[id + 1]); cw from GMPC_CPU_W =
 * per-worker weights (default equal = the original split). Rollouts are independent and the update serial: any split
 * gives the same plan bytes. */
static void run_part(cpu *C, int id)
{
    int ng = C->gb - C->ga;
    int a = C->ga + (int)lround(ng * C->cw[id]), b = C->ga + (int)lround(ng * C->cw[id + 1]);
    const double t0 = C->wn[id] >= 0 ? gmpc_now_ms() : 0;
    for (int i = a; i < b; i++) (C->g->c.model == GMPC_FULL ? fo_group : srbd_group)(C, VLANES * i);
    const double dt = gmpc_now_ms() - t0;
    C->wlast[id] = dt;
    C->wt[id] += dt; C->wn[id]++;
    if (dt > C->wmax[id]) C->wmax[id] = dt;
}

static void group_range(void *arg, int i0, int i1)
{
    cpu *C = arg;
    for (int i = i0; i < i1; i++) (C->g->c.model == GMPC_FULL ? fo_group : srbd_group)(C, VLANES * i);
}

static long futex(atomic_int *a, int op, int v) { return syscall(SYS_futex, (int *)a, op, v, NULL, NULL, 0); }

__attribute__((noinline)) static void *worker_loop(void *arg)
{
    worker *w = arg;
    cpu *C = w->C;
    int seen = 0;
    for (;;) {
        int gen;
        if (C->spin_ns < 0) {
            while ((gen = atomic_load_explicit(&C->go, memory_order_acquire)) == seen) {
                if (atomic_load_explicit(&C->quit, memory_order_relaxed)) return NULL;
            }
        } else {      /* bounded spin, then sleep until the next job (or a wake-up: spin again with a fresh budget) */
            for (;;) {
                const double tend = gmpc_now_ms() + C->spin_ns * 1e-6;
                int k = 0;
                while ((gen = atomic_load_explicit(&C->go, memory_order_acquire)) == seen) {
                    if (atomic_load_explicit(&C->quit, memory_order_relaxed)) return NULL;
                    if (++k == 64) { k = 0; if (gmpc_now_ms() > tend) break; }
                }
                if (gen != seen) break;
                atomic_fetch_add(&C->nsleep, 1);
                if (atomic_load(&C->go) == seen && !atomic_load(&C->quit)) futex(&C->go, FUTEX_WAIT_PRIVATE, seen);
                atomic_fetch_sub(&C->nsleep, 1);
            }
        }
        seen = gen;
        if (C->spin_ns >= 0 && atomic_load(&C->quit)) return NULL;
        run_part(C, w->id);
        atomic_fetch_add_explicit(&C->done, 1, memory_order_acq_rel);
    }
}

/* GMPC_CPU_PIN=c0,c1,..: thread id places itself on the id-th CPU (k3_place.h: on the K3 an A100 CPU needs the
 * thread's own TID registered first, so placement is done by the thread itself, never by its creator) */
static void pin(int id)
{
    const int c = k3_cpu_list_at(getenv("GMPC_CPU_PIN"), id);
    if (c >= 0 && sched_getcpu() != c && k3_place_self(c)) exit(4);
}

static void *worker_main(void *arg)      /* places itself first: no frame of the worker loop exists yet */
{
    pin(((worker *)arg)->id);
    return worker_loop(arg);
}

static void team_run(cpu *C)       /* one job over groups [ga, gb) on the own workers; the caller is worker 0 */
{
    atomic_store_explicit(&C->done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&C->go, 1, memory_order_seq_cst);
    if (C->spin_ns >= 0 && atomic_load(&C->nsleep)) futex(&C->go, FUTEX_WAKE_PRIVATE, INT_MAX);
    run_part(C, 0);
    while (atomic_load_explicit(&C->done, memory_order_acquire) < C->nt - 1) ;
}

/* ---- idle-opt split mode (CPU+GPU, gmpc_split.c): the team runs a group range of an iteration */
void gmpc_cpu_split_wake(struct gmpc *g)          /* plan start: sleeping workers wake and spin (fresh budget) */
{
    cpu *C = g->impl;
    if (C->spin_ns >= 0 && atomic_load(&C->nsleep)) futex(&C->go, FUTEX_WAKE_PRIVATE, INT_MAX);
}
void gmpc_cpu_split_begin(struct gmpc *g, const gmpc_input *in)
{
    cpu *C = g->impl;
    memcpy(C->P, g->P, sizeof C->P);
    float *P = C->P;
    P[GP_CX] = in->cx; P[GP_CY] = in->cy; P[GP_VX] = in->vx; P[GP_WZ] = in->wz; P[GP_SVY] = in->vy;
    P[GP_HC] = cosf(in->heading); P[GP_HS] = sinf(in->heading); P[GP_T0] = in->t0; P[GP_SZREF] = in->zref;
    C->in = in;
    if (g->c.model == GMPC_FULL) make_maps(in->patch, g->c.map_n, g->c.map_res, C->maps);
}
/* vq-integ2: groups [ga + i0, ga + i1) of the current split range (external fork-join body) */
static void group_range_split(void *arg, int i0, int i1)
{
    cpu *C = arg;
    group_range(C, C->ga + i0, C->ga + i1);
}
/* groups [g0, g1) of iteration it around the nodes Yb (rows 4 g0 .. of rew / Ys); traj: the mean sample's trajectory.
 * vq-integ2: with an external fork-join (gmpc_cpu_set_par, e.g. the walker team) the range is split over it instead of
 * the own workers (every group independent: same bytes for any partition) */
void gmpc_cpu_split_run(struct gmpc *g, const float *Yb, int it, int g0, int g1, float *traj)
{
    cpu *C = g->impl;
    memcpy(C->Yb, Yb, (g->HN + 1) * 48);
    C->it = it; C->traj = traj; C->ga = g0; C->gb = g1;
    if (g1 <= g0) return;
    if (C->par) C->par(C->pctx, g1 - g0, group_range_split, C);
    else team_run(C);
}
void gmpc_cpu_set_spin(struct gmpc *g, double us)
{
    cpu *C = g->impl;
    C->spin_ns = us < 0 ? -1 : (long)(us * 1e3);
}
void gmpc_cpu_split_bufs(struct gmpc *g, float **rew, float **Ys)
{
    cpu *C = g->impl;
    *rew = C->rew; *Ys = C->Ys;
}
/* per-worker part times of the last job (ms) and group counts; returns the number of workers */
int gmpc_cpu_split_wtimes(struct gmpc *g, double *last_ms)
{
    cpu *C = g->impl;
    for (int i = 0; i < C->nt; i++) last_ms[i] = C->wlast[i];
    return C->nt;
}

static int cpu_plan(struct gmpc *g, const gmpc_input *in, gmpc_output *out)
{
    cpu *C = g->impl;
    double t0 = gmpc_now_ms();
    int nd = in->ndiffuse ? in->ndiffuse : g->c.ndiffuse, K = g->HN + 1;
    memcpy(C->P, g->P, sizeof C->P);
    float *P = C->P;
    P[GP_CX] = in->cx; P[GP_CY] = in->cy; P[GP_VX] = in->vx; P[GP_WZ] = in->wz; P[GP_SVY] = in->vy;
    P[GP_HC] = cosf(in->heading); P[GP_HS] = sinf(in->heading); P[GP_T0] = in->t0; P[GP_SZREF] = in->zref;
    C->in = in;
    if (g->c.model == GMPC_FULL) make_maps(in->patch, g->c.map_n, g->c.map_res, C->maps);
    memcpy(C->Yb, out->nodes, K * 48);
    float rmean = 0;
    for (int it = 0; it < nd; it++) {
        C->it = it;
        C->traj = it == nd - 1 ? out->traj : NULL;
        if (C->par) C->par(C->pctx, (g->N + VLANES) / VLANES, group_range, C);   /* same groups, same arithmetic */
        else team_run(C);
        gmpc_update(g, C->rew, C->Ys, C->Yb, &rmean);
    }
    memcpy(out->nodes, C->Yb, K * 48);
    out->rew_mean = rmean; out->rew_nominal = C->rew[g->N];
    if (out->u0) {
        float u[(GMPC_MAXH + 1) * 12];
        gmpc_nodes_to_u(g, out->nodes, u);
        for (int i = 0; i < 12; i++) {
            if (g->c.model == GMPC_FULL) {
                float a = u[i] < -1 ? -1 : (u[i] > 1 ? 1 : u[i]);
                int k = i % 3;
                out->u0[i] = g->P[GP_JLO0 + 2 * k] + (a + 1) * 0.5f * (g->P[GP_JHI0 + 2 * k] - g->P[GP_JLO0 + 2 * k]);
            } else out->u0[i] = u[i];
        }
    }
    out->t_wall_ms = out->t_dev_ms = gmpc_now_ms() - t0;
    return 0;
}

static int cpu_last(struct gmpc *g, float *rew, float *Ys)
{
    cpu *C = g->impl;
    size_t N1 = g->N + 1;
    if (rew) memcpy(rew, C->rew, N1 * 4);
    if (Ys) memcpy(Ys, C->Ys, N1 * (g->HN + 1) * 48);
    return 0;
}

static void cpu_close(struct gmpc *g)
{
    cpu *C = g->impl;
    if (C) {
#ifdef GMPC_PROF
        {
            unsigned long tot = 0;
            for (int i = 0; i < 9; i++) tot += prof_t[i];
            printf("GMPC_PROF ticks=%lu", tot);
            for (int i = 0; i < 9; i++) printf(" %s=%.1f%%", prof_n[i], 100.0 * prof_t[i] / (tot ? tot : 1));
            printf("\n");
        }
#endif
        if (getenv("GMPC_CPU_TIMES") && !C->par) {
            int ng = (g->N + VLANES) / VLANES;
            printf("GMPC_CPU_TIMES");
            for (int i = 0; i < C->nt; i++)
                printf(" w%d:groups=%d,mean=%.3f,max=%.3f", i, (int)(lround(ng * C->cw[i + 1]) - lround(ng * C->cw[i])),
                       C->wn[i] ? C->wt[i] / C->wn[i] : 0, C->wmax[i]);
            printf("\n");
        }
        atomic_store(&C->quit, 1);
        if (C->spin_ns >= 0) { atomic_fetch_add(&C->go, 1); futex(&C->go, FUTEX_WAKE_PRIVATE, INT_MAX); }   /* sleepers: value changed */
        for (int i = 1; i < C->nt; i++) pthread_join(C->w[i].th, NULL);
        free(C->maps); free(C->Ys); free(C->rew); free(C->Yb);
        free(C);
    }
    free(g);
}

/* vq-integ: run each iteration's sample groups through par (n groups of four samples, body(arg, i0, i1) over any split)
 * instead of the backend's own workers; open the handle with cpu_threads 1 so no spinning workers exist. Every sample's
 * rollout is independent and the update is serial, so the plan is byte-identical for any split. */
void gmpc_split_set_par(gmpc *g, gmpc_par_fn par, void *pctx);
void gmpc_cpu_set_par(gmpc *g, gmpc_par_fn par, void *pctx)
{
    if (g->c.backend == GMPC_SPLIT) { gmpc_split_set_par(g, par, pctx); return; }   /* vq-integ2: the split's CPU half */
    cpu *C = g->impl;
    C->par = par; C->pctx = pctx;
}

gmpc *gmpc_cpu_open(const gmpc_cfg *c)
{
    struct gmpc *g = calloc(1, sizeof *g);
    cpu *C = calloc(1, sizeof *C);
    g->impl = C; g->plan = cpu_plan; g->close = cpu_close; g->last = cpu_last;
    C->g = g;
    C->nt = c->cpu_threads < 1 ? 1 : (c->cpu_threads > 16 ? 16 : c->cpu_threads);
    C->spin_ns = getenv("GMPC_CPU_SPIN_US") ? (long)(atof(getenv("GMPC_CPU_SPIN_US")) * 1e3) : -1;
    C->ga = 0; C->gb = (c->nsample + VLANES) / VLANES;
    if (gmpc_common_init(g, c)) { C->nt = 1; cpu_close(g); return NULL; }
    size_t N1 = c->nsample + 1, NK = (size_t)(c->hnode + 1) * 12;
    C->maps = calloc((size_t)c->map_n * c->map_n * 8, 4);
    C->Ys = calloc(N1 + VLANES, NK * 4);
    C->rew = calloc(N1 + VLANES, 4);
    C->Yb = calloc(NK, 4);
    {
        double w[16], tot = 0;
        const char *ws = getenv("GMPC_CPU_W");
        for (int i = 0; i < C->nt; i++) w[i] = 1;
        for (int i = 0; ws && *ws && i < C->nt; i++) { w[i] = atof(ws); ws = strchr(ws, ','); if (ws) ws++; else break; }
        for (int i = 0; i < C->nt; i++) tot += w[i] > 0 ? w[i] : 0;
        C->cw[0] = 0;
        for (int i = 0; i < C->nt; i++) C->cw[i + 1] = C->cw[i] + (w[i] > 0 ? w[i] : 0) / tot;
        C->cw[C->nt] = 1;
    }
    pin(0);
    for (int i = 1; i < C->nt; i++) {
        C->w[i].C = C; C->w[i].id = i;
        pthread_create(&C->w[i].th, NULL, worker_main, &C->w[i]);
    }
    return g;
}
