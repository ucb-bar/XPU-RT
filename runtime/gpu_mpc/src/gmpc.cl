/* gmpc.cl: sampling-MPC kernels for the Adreno 623 (built after gmpc_model.h, with the static parameters as PRMV_<i>
 * literals and: NSAMP (samples, the mean is sample NSAMP), HZ (ticks), HN (nodes - 1), NSUB, WG (rollout work-group),
 * UWG / CH (update work-group, samples per update work-group), FULL (1 full order, 0 SRBD)).
 * Per plan: [k_maps] then per annealing iteration k_*_roll (samples, rewards) and k_upd (softmax-weighted node mean:
 * per-work-group partial sums, the last work-group to finish adds them up). No work-group waits for another. */
#define K (HN + 1)
#define NK (K * 12)
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
/* precision study: -DFO_P1_HALF / FO_P2_HALF / FO_RW_HALF / SRBD_HALF run that block in half precision */
#if GEN_ORDER == 1
#define GEN_P1 GEN_FO_P1_D
#define GEN_P2 GEN_FO_P2_D
#define GEN_RW GEN_FO_RW_D
#define GEN_HIPX GEN_FO_HIP_D
#elif GEN_ORDER == 3
#define GEN_P1 GEN_FO_P1_R
#define GEN_P2 GEN_FO_P2_R
#define GEN_RW GEN_FO_RW_R
#define GEN_HIPX GEN_FO_HIP_R
#elif GEN_ORDER == 2
#define GEN_P1 GEN_FO_P1_L
#define GEN_P2 GEN_FO_P2_L
#define GEN_RW GEN_FO_RW_L
#define GEN_HIPX GEN_FO_HIP_L
#else
#if FO_P1_HALF
#define GEN_P1 GEN_FO_P1_H
#else
#define GEN_P1 GEN_FO_P1
#endif
#if FO_LEAN
#define GEN_P2 GEN_FO_P2R
#elif FO_P2_HALF
#define GEN_P2 GEN_FO_P2_H
#else
#define GEN_P2 GEN_FO_P2
#endif
#if FO_RW_HALF
#define GEN_RW GEN_FO_RW_H
#define GEN_HIPX GEN_FO_HIP_H
#else
#define GEN_RW GEN_FO_RW
#define GEN_HIPX GEN_FO_HIP
#endif
#endif
#if SRBD_HALF
#define GEN_SR GEN_SRBD_H
#else
#define GEN_SR GEN_SRBD
#endif

/* heightmap patch -> map A (height, d/dx, d/dy as np.gradient, foothold cost) and map B (filled = 0.2 m max filter):
 * dial_go1._maps and _plan_one */
__kernel void k_maps(__global const float *patch, __write_only image2d_t ima, __write_only image2d_t imb)
{
    int n = (int)PRM(GP_MAPN), i = get_global_id(0);
    if (i >= n * n) return;
    int iy = i / n, ix = i % n;
    int kf = FILLK / 2, ke = EDGEK / 2;
    float mx = -1e30f, emx = -1e30f, emn = 1e30f;
    for (int dy = -kf; dy <= kf; dy++) for (int dx = -kf; dx <= kf; dx++) {
        int y = clamp(iy + dy, 0, n - 1), x = clamp(ix + dx, 0, n - 1);
        float h = patch[y * n + x];
        mx = fmax(mx, h);
        if (dy >= -ke && dy <= ke && dx >= -ke && dx <= ke) { emx = fmax(emx, h); emn = fmin(emn, h); }
    }
    float h = patch[i];
    float edge = (emx - emn) > 0.04f ? 1.0f : 0.0f, hole = h < mx - 0.15f ? 2.0f : 0.0f;
    int x0 = max(ix - 1, 0), x1 = min(ix + 1, n - 1), y0 = max(iy - 1, 0), y1 = min(iy + 1, n - 1);
    float gx = (patch[iy * n + x1] - patch[iy * n + x0]) / ((x1 - x0) * PRM(GP_MAPRES));
    float gy = (patch[y1 * n + ix] - patch[y0 * n + ix]) / ((y1 - y0) * PRM(GP_MAPRES));
    write_imagef(ima, (int2)(ix, iy), (float4)(h, gx, gy, fmax(edge, hole)));
    write_imagef(imb, (int2)(ix, iy), (float4)(mx, 0.0f, 0.0f, 0.0f));
}

/* scalar declarations / node loads (the kernels hold all state in named scalars: see tools/gen/trace.cc) */
#define D3(p) float p##0, p##1, p##2
#define D4(p) float p##0, p##1, p##2, p##3
#define D6(p) float p##0, p##1, p##2, p##3, p##4, p##5
#define D12(p) float p##0, p##1, p##2, p##3, p##4, p##5, p##6, p##7, p##8, p##9, p##10, p##11

/* gmpc-efficient energy cost (built only with -DWEN=1, i.e. P[GP_WTAU] or P[GP_WPOS] > 0): per lane = per leg, per substep,
 * the clipped PD torque of joints 0..2 at the substep start; copper R/Kt^2 (tau / (G eta_g))^2 and positive power max(tau qd, 0),
 * x 0.01 (per 100 W); the lanes' racc sum covers all 12 joints (same as fo_energy in gmpc_model.h). */
#ifndef WEN
#define WEN 0
#endif
#if WEN
#define EN_TAU(tg, q, qd, k) clamp(G_ACT[4 * (k)] * ((tg) - (q)) - G_ACT[4 * (k) + 1] * (qd), -G_ACT[4 * (k) + 2], G_ACT[4 * (k) + 2])
#define EN_J(tg, q, qd, k, c) (PRM(GP_WTAU) * (c) * EN_TAU(tg, q, qd, k) * EN_TAU(tg, q, qd, k) + PRM(GP_WPOS) * fmax(EN_TAU(tg, q, qd, k) * (qd), 0.0f))
#define EN_LEG() (0.01f * (EN_J(tg0, q0, qd0, 0, 0.69132996f) + EN_J(tg1, q1, qd1, 1, 0.69132996f) + EN_J(tg2, q2, qd2, 2, 0.30725776f)))
#endif
#if FULL
#if FO_ILP2
/* ---- full order, two samples per work-item (float2: .x sample 2p, .y sample 2p + 1): 4 work-items per sample pair,
 * generated blocks _V2; opt-in (GMPC_ILP2=1), same arithmetic per sample as k_fo_roll */
typedef struct { float2 x, y, z, w; } H4V2;
INL H4V2 hmap2(MAPT m, CP float *P, float2 x, float2 y)
{
    H4 a = hmap(m, P, x.x, y.x), b = hmap(m, P, x.y, y.y);
    H4V2 r = {(float2)(a.x, b.x), (float2)(a.y, b.y), (float2)(a.z, b.z), (float2)(a.w, b.w)};
    return r;
}
#undef GEN_P1
#undef GEN_P2
#undef GEN_RW
#undef GEN_HIPX
#define GEN_P1 GEN_FO_P1_V2
#define GEN_P2 GEN_FO_P2_V2
#define GEN_RW GEN_FO_RW_V2
#define GEN_HIPX GEN_FO_HIP_V2
#define GEN_RW1X GEN_FO_RW1_V2
#define F2(p) float2 p##0, p##1, p##2
#define F4(p) float2 p##0, p##1, p##2, p##3
#define F6(p) float2 p##0, p##1, p##2, p##3, p##4, p##5
#define YL2(j) float2 y##j##_0 = (float2)(Ya[(j) * 12 + 3 * L], Yb2[(j) * 12 + 3 * L]), \
    y##j##_1 = (float2)(Ya[(j) * 12 + 3 * L + 1], Yb2[(j) * 12 + 3 * L + 1]), y##j##_2 = (float2)(Ya[(j) * 12 + 3 * L + 2], Yb2[(j) * 12 + 3 * L + 2])
#define TGT2(c, a) (VS(PRM(GP_JLO##c)) + (clamp(a, -1.0f, 1.0f) + 1.0f) * 0.5f * (VS(PRM(GP_JHI##c)) - VS(PRM(GP_JLO##c))))
#define XS2 28
#define XSUM2(i) const float2 IS##i = xch[xb0 + (i)] + xch[xb0 + XS2 + (i)] + xch[xb0 + 2 * XS2 + (i)] + xch[xb0 + 3 * XS2 + (i)]
#define PSUM2(i) const float2 PS##i = xch[xb0 + 21 + (i)] + xch[xb0 + XS2 + 21 + (i)] + xch[xb0 + 2 * XS2 + 21 + (i)] + xch[xb0 + 3 * XS2 + 21 + (i)]
#define NPAIR ((NSAMP + 2) / 2)
#define BU(j, c) (Bk[j] * y##j##_##c)
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void k_fo_roll(__constant float *P, __read_only image2d_t mapa, __read_only image2d_t mapb, __global const float *x0,
               __global const float *Yb, __global const float *Bm, __global const float *sig, __global float *Ys,
               __global float *rew, __global float *traj, unsigned seed, int it)
{
    __local float2 xch[WG * XS2];
    const int lid = get_local_id(0), gid = get_global_id(0);
    const int L = gid & 3, p0 = gid >> 2, pact = p0 < NPAIR, p = pact ? p0 : NPAIR - 1;
    const int na = 2 * p, nb0 = 2 * p + 1, actb = pact && nb0 <= NSAMP, nb = nb0 <= NSAMP ? nb0 : NSAMP;
    const int XB = lid * XS2, xb0 = (lid & ~3) * XS2;
    const float SX = L >= 2 ? -1.0f : 1.0f, SY = (L & 1) ? -1.0f : 1.0f;
    const float PHS = L == 0 ? PRM(GP_PH0) : (L == 1 ? PRM(GP_PH1) : (L == 2 ? PRM(GP_PH2) : PRM(GP_PH3)));
    for (int s2 = 0; s2 < 2; s2++) {
        int n = s2 ? nb : na, act = s2 ? actb : pact;
        __global float *Yw = Ys + (size_t)n * NK;
        for (int j = 0; j < K; j++)
            for (int c = 0; c < 3; c++) {
                int idx = j * 12 + 3 * L + c;
                float y = Yb[idx];
                if (j > 0 && n < NSAMP) y += sig[it * K + j] * gm_normal(seed, (unsigned)it, (unsigned)n, (unsigned)idx);
                y = clamp(y, -1.0f, 1.0f);
                if (act) Yw[idx] = y;
            }
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    __global const float *Ya = pact ? (__global const float *)(Ys + (size_t)na * NK) : Yb;
    __global const float *Yb2 = actb ? (__global const float *)(Ys + (size_t)nb * NK) : Yb;
    YL2(0); YL2(1); YL2(2);
#if K > 3
    YL2(3);
#endif
#if K > 4
    YL2(4);
#endif
#if K > 5
    YL2(5);
#endif
#if K > 6
    YL2(6);
#endif
#if K > 7
    YL2(7);
#endif
#if K > 8
    YL2(8);
#endif
    if (!pact) { y0_0 = clamp(y0_0, -1.0f, 1.0f); y0_1 = clamp(y0_1, -1.0f, 1.0f); y0_2 = clamp(y0_2, -1.0f, 1.0f); }
    if (!actb) { y0_0.y = clamp(y0_0.y, -1.0f, 1.0f); y0_1.y = clamp(y0_1.y, -1.0f, 1.0f); y0_2.y = clamp(y0_2.y, -1.0f, 1.0f); }
    F2(bp); F4(bq); F2(bv); F2(bw); F2(q); F2(qd); F2(tg);
    F2(wc); F2(ws); F2(wDi); F2(wu); F6(wU0_); F6(wU1_); F6(wU2_); F6(wcb0_); F6(wcb1_); F6(wcb2_);
    bp0 = x0[0]; bp1 = x0[1]; bp2 = x0[2]; bq0 = x0[3]; bq1 = x0[4]; bq2 = x0[5]; bq3 = x0[6];
    bv0 = x0[19]; bv1 = x0[20]; bv2 = x0[21]; bw0 = x0[22]; bw1 = x0[23]; bw2 = x0[24];
    q0 = x0[7 + 3 * L]; q1 = x0[8 + 3 * L]; q2 = x0[9 + 3 * L]; qd0 = x0[25 + 3 * L]; qd1 = x0[26 + 3 * L]; qd2 = x0[27 + 3 * L];
    const float DTS = PRM(GP_DT) / NSUB;
    float2 racc = 0.0f;
#if WEN
    float2 eacc = 0.0f;
#endif
    for (int k = 0; k < HZ; k++) {
        __global const float *Bk = Bm + k * K;
        float2 a0 = BU(0, 0) + BU(1, 0) + BU(2, 0), a1 = BU(0, 1) + BU(1, 1) + BU(2, 1), a2 = BU(0, 2) + BU(1, 2) + BU(2, 2);
#if K > 3
        a0 += BU(3, 0); a1 += BU(3, 1); a2 += BU(3, 2);
#endif
#if K > 4
        a0 += BU(4, 0); a1 += BU(4, 1); a2 += BU(4, 2);
#endif
#if K > 5
        a0 += BU(5, 0); a1 += BU(5, 1); a2 += BU(5, 2);
#endif
#if K > 6
        a0 += BU(6, 0); a1 += BU(6, 1); a2 += BU(6, 2);
#endif
#if K > 7
        a0 += BU(7, 0); a1 += BU(7, 1); a2 += BU(7, 2);
#endif
#if K > 8
        a0 += BU(8, 0); a1 += BU(8, 1); a2 += BU(8, 2);
#endif
        tg0 = TGT2(0, a0); tg1 = TGT2(1, a1); tg2 = TGT2(2, a2);
        for (int s = 0; s < NSUB; s++) {
#if WEN
            eacc += EN_LEG();
#endif
            GEN_P1
            barrier(CLK_LOCAL_MEM_FENCE);
            XSUM2(0); XSUM2(1); XSUM2(2); XSUM2(3); XSUM2(4); XSUM2(5); XSUM2(6); XSUM2(7); XSUM2(8); XSUM2(9); XSUM2(10);
            XSUM2(11); XSUM2(12); XSUM2(13); XSUM2(14); XSUM2(15); XSUM2(16); XSUM2(17); XSUM2(18); XSUM2(19); XSUM2(20);
            PSUM2(0); PSUM2(1); PSUM2(2); PSUM2(3); PSUM2(4); PSUM2(5);
            barrier(CLK_LOCAL_MEM_FENCE);
            GEN_P2
        }
        const float TT = PRM(GP_T0) + (k + 1) * PRM(GP_DT);
        float2 RL = 0.0f, RB = 0.0f, HIP;
#if COSTV1
        GEN_RW1X
#else
        GEN_HIPX
        xch[XB] = HIP;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float2 HSUM = xch[xb0] + xch[xb0 + XS2] + xch[xb0 + 2 * XS2] + xch[xb0 + 3 * XS2];
        barrier(CLK_LOCAL_MEM_FENCE);
        GEN_RW
#endif
        racc += RL + (L == 0 ? RB : (float2)(0.0f));
#if WEN
        racc -= eacc * (1.0f / NSUB); eacc = (float2)(0.0f);
#endif
        for (int s2 = 0; s2 < 2; s2++) {
            int n0 = s2 ? nb0 : na;
            if (pact && n0 == NSAMP) {
                __global float *o = traj + k * 37;
#define C2(v) (s2 ? (v).y : (v).x)
                o[7 + 3 * L] = C2(q0); o[8 + 3 * L] = C2(q1); o[9 + 3 * L] = C2(q2); o[25 + 3 * L] = C2(qd0); o[26 + 3 * L] = C2(qd1); o[27 + 3 * L] = C2(qd2);
                if (L == 0) {
                    o[0] = C2(bp0); o[1] = C2(bp1); o[2] = C2(bp2); o[3] = C2(bq0); o[4] = C2(bq1); o[5] = C2(bq2); o[6] = C2(bq3);
                    o[19] = C2(bv0); o[20] = C2(bv1); o[21] = C2(bv2); o[22] = C2(bw0); o[23] = C2(bw1); o[24] = C2(bw2);
                }
            }
        }
    }
    xch[XB] = racc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (L == 0) {
        float2 r = (xch[xb0] + xch[xb0 + XS2] + xch[xb0 + 2 * XS2] + xch[xb0 + 3 * XS2]) * (1.0f / HZ);
        if (pact) rew[na] = r.x;
        if (actb) rew[nb] = r.y;
    }
}
#else
/* full order: 4 work-items per sample (lane = leg FR FL RR RL); the trunk's articulated inertia is summed in local
 * memory in lane order (identical trunk solves on the 4 lanes) */
#define XS 28
#define YL(j) float y##j##_0 = Yn[(j) * 12 + 3 * L], y##j##_1 = Yn[(j) * 12 + 3 * L + 1], y##j##_2 = Yn[(j) * 12 + 3 * L + 2]
#define BU(j, c) (Bk[j] * y##j##_##c)
#define XSUM(i) const float IS##i = xch[xb0 + (i)] + xch[xb0 + XS + (i)] + xch[xb0 + 2 * XS + (i)] + xch[xb0 + 3 * XS + (i)]
#define PSUM(i) const float PS##i = xch[xb0 + 21 + (i)] + xch[xb0 + XS + 21 + (i)] + xch[xb0 + 2 * XS + 21 + (i)] + xch[xb0 + 3 * XS + 21 + (i)]
#if FO_HALFSG || FO_FULLSG
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#endif
#if FO_NOP1
#define GEN_ZW(i, v) v = 0.0f;
#endif
#if FO_HALFSG
#define FO_ATTR __attribute__((reqd_work_group_size(WG, 1, 1), qcom_reqd_sub_group_size("half")))
#elif FO_FULLSG
#define FO_ATTR __attribute__((reqd_work_group_size(WG, 1, 1), qcom_reqd_sub_group_size("full")))
#else
#define FO_ATTR __attribute__((reqd_work_group_size(WG, 1, 1)))
#endif
/* the 48 per-leg ABA terms kept between the phases (FO_WLOCAL: in local memory across the exchange) */
#define WLIST(X) X(0, wc0) X(1, wc1) X(2, wc2) X(3, ws0) X(4, ws1) X(5, ws2) X(6, wDi0) X(7, wDi1) X(8, wDi2) X(9, wu0) X(10, wu1) X(11, wu2) \
    X(12, wU0_0) X(13, wU0_1) X(14, wU0_2) X(15, wU0_3) X(16, wU0_4) X(17, wU0_5) X(18, wU1_0) X(19, wU1_1) X(20, wU1_2) X(21, wU1_3) \
    X(22, wU1_4) X(23, wU1_5) X(24, wU2_0) X(25, wU2_1) X(26, wU2_2) X(27, wU2_3) X(28, wU2_4) X(29, wU2_5) X(30, wcb0_0) X(31, wcb0_1) \
    X(32, wcb0_2) X(33, wcb0_3) X(34, wcb0_4) X(35, wcb0_5) X(36, wcb1_0) X(37, wcb1_1) X(38, wcb1_2) X(39, wcb1_3) X(40, wcb1_4) \
    X(41, wcb1_5) X(42, wcb2_0) X(43, wcb2_1) X(44, wcb2_2) X(45, wcb2_3) X(46, wcb2_4) X(47, wcb2_5)
#define WST(i, v) wl[(i) * WG + lid] = v;
#define WLD(i, v) v = wl[(i) * WG + lid];
__kernel FO_ATTR
void k_fo_roll(__constant float *P, __read_only image2d_t mapa, __read_only image2d_t mapb, __global const float *x0,
               __global const float *Yb, __global const float *Bm, __global const float *sig, __global float *Ys,
               __global float *rew, __global float *traj, unsigned seed, int it
#if SPLIT
               , int nend, volatile __global atomic_int *scnt, __global int *sflag, int seqv
#endif
               )
{
    __local float xch[WG * XS];
#if FO_WLOCAL
    __local float wl[48 * WG];
#endif
#if FO_YLOCAL
    __local float yl[K * 3 * WG];
#endif
    const int lid = get_local_id(0), gid = get_global_id(0);
#if SPLIT
    /* idle-opt split mode (CPU+GPU): this launch evaluates samples [0, nend), nend <= NSAMP (the CPU team runs the rest,
     * including the mean sample) */
    const int L = gid & 3, n0 = gid >> 2, act = n0 < nend, n = act ? n0 : NSAMP;
#else
    const int L = gid & 3, n0 = gid >> 2, act = n0 <= NSAMP, n = act ? n0 : NSAMP;
#endif
#if OCC_PROBE
    volatile __global atomic_int *occ = (volatile __global atomic_int *)(Ys + (size_t)(NSAMP + 1) * NK);
    if (lid == 0) { int a = atomic_fetch_add_explicit(occ, 1, memory_order_relaxed, memory_scope_device) + 1;
                    atomic_fetch_max_explicit(occ + 1, a, memory_order_relaxed, memory_scope_device); }
#endif
    const int XB = lid * XS, xb0 = (lid & ~3) * XS;
    const float SX = L >= 2 ? -1.0f : 1.0f, SY = (L & 1) ? -1.0f : 1.0f;
    const float PHS = L == 0 ? PRM(GP_PH0) : (L == 1 ? PRM(GP_PH1) : (L == 2 ? PRM(GP_PH2) : PRM(GP_PH3)));
    /* this lane's nodes: Yb + noise (node 0 fixed, the mean sample unperturbed), clipped, stored to Ys */
    __global float *Yw = Ys + (size_t)n * NK;
    for (int j = 0; j < K; j++)
        for (int c = 0; c < 3; c++) {
            int idx = j * 12 + 3 * L + c;
            float y = Yb[idx];
            if (j > 0 && n < NSAMP) y += sig[it * K + j] * gm_normal(seed, (unsigned)it, (unsigned)n, (unsigned)idx);
            y = clamp(y, -1.0f, 1.0f);
            if (act) Yw[idx] = y;
        }
    __global const float *Yn = act ? (__global const float *)Yw : Yb;      /* inactive lanes (padding) roll out the clipped mean */
#if FO_YLOCAL
    for (int j = 0; j < K; j++) for (int c = 0; c < 3; c++) yl[(j * 3 + c) * WG + lid] = act ? Yn[j * 12 + 3 * L + c] : (j == 0 ? clamp(Yn[3 * L + c], -1.0f, 1.0f) : Yn[j * 12 + 3 * L + c]);
#undef YL
#define YL(j)
#undef BU
#define BU(j, c) (Bk[j] * yl[((j) * 3 + (c)) * WG + lid])
#endif
    YL(0); YL(1); YL(2);
#if K > 3
    YL(3);
#endif
#if K > 4
    YL(4);
#endif
#if K > 5
    YL(5);
#endif
#if K > 6
    YL(6);
#endif
#if K > 7
    YL(7);
#endif
#if K > 8
    YL(8);
#endif
#if !FO_YLOCAL
    if (!act) {      /* the padding lanes saw Yb unclipped */
        y0_0 = clamp(y0_0, -1.0f, 1.0f); y0_1 = clamp(y0_1, -1.0f, 1.0f); y0_2 = clamp(y0_2, -1.0f, 1.0f);
    }
#endif
    D3(bp); D4(bq); D3(bv); D3(bw); D3(q); D3(qd); D3(tg);
    D3(wc); D3(ws); D3(wDi); D3(wu); D6(wU0_); D6(wU1_); D6(wU2_); D6(wcb0_); D6(wcb1_); D6(wcb2_);
#if FO_NOP1
    WLIST(GEN_ZW)
    for (int i = 0; i < 27; i++) xch[XB + i] = 0.1f;
#endif
    bp0 = x0[0]; bp1 = x0[1]; bp2 = x0[2]; bq0 = x0[3]; bq1 = x0[4]; bq2 = x0[5]; bq3 = x0[6];
    bv0 = x0[19]; bv1 = x0[20]; bv2 = x0[21]; bw0 = x0[22]; bw1 = x0[23]; bw2 = x0[24];
    q0 = x0[7 + 3 * L]; q1 = x0[8 + 3 * L]; q2 = x0[9 + 3 * L]; qd0 = x0[25 + 3 * L]; qd1 = x0[26 + 3 * L]; qd2 = x0[27 + 3 * L];
    const float DTS = PRM(GP_DT) / NSUB;
    float racc = 0.0f;
#if WEN
    float eacc = 0.0f;
#endif
    for (int k = 0; k < HZ; k++) {
        __global const float *Bk = Bm + k * K;
        float a0 = BU(0, 0) + BU(1, 0) + BU(2, 0), a1 = BU(0, 1) + BU(1, 1) + BU(2, 1), a2 = BU(0, 2) + BU(1, 2) + BU(2, 2);
#if K > 3
        a0 += BU(3, 0); a1 += BU(3, 1); a2 += BU(3, 2);
#endif
#if K > 4
        a0 += BU(4, 0); a1 += BU(4, 1); a2 += BU(4, 2);
#endif
#if K > 5
        a0 += BU(5, 0); a1 += BU(5, 1); a2 += BU(5, 2);
#endif
#if K > 6
        a0 += BU(6, 0); a1 += BU(6, 1); a2 += BU(6, 2);
#endif
#if K > 7
        a0 += BU(7, 0); a1 += BU(7, 1); a2 += BU(7, 2);
#endif
#if K > 8
        a0 += BU(8, 0); a1 += BU(8, 1); a2 += BU(8, 2);
#endif
        tg0 = fo_target(P, 0, a0); tg1 = fo_target(P, 1, a1); tg2 = fo_target(P, 2, a2);
        for (int s = 0; s < NSUB; s++) {
#if WEN
            eacc += EN_LEG();
#endif
#if !FO_NOP1
            GEN_P1
#endif
#if FO_WLOCAL
            WLIST(WST)
#endif
#if !FO_NOBAR
            barrier(CLK_LOCAL_MEM_FENCE);
#endif
            XSUM(0); XSUM(1); XSUM(2); XSUM(3); XSUM(4); XSUM(5); XSUM(6); XSUM(7); XSUM(8); XSUM(9); XSUM(10);
            XSUM(11); XSUM(12); XSUM(13); XSUM(14); XSUM(15); XSUM(16); XSUM(17); XSUM(18); XSUM(19); XSUM(20);
            PSUM(0); PSUM(1); PSUM(2); PSUM(3); PSUM(4); PSUM(5);
#if !FO_NOBAR
            barrier(CLK_LOCAL_MEM_FENCE);
#endif
#if FO_WLOCAL
            WLIST(WLD)
#endif
#if !FO_NOP2
            GEN_P2
#endif
        }
        const float TT = PRM(GP_T0) + (k + 1) * PRM(GP_DT);
        float RL = 0.0f, RB = 0.0f, HIP;
#if COSTV1
        GEN_FO_RW1
#elif !FO_NORW
        GEN_HIPX
        xch[XB] = HIP;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float HSUM = xch[xb0] + xch[xb0 + XS] + xch[xb0 + 2 * XS] + xch[xb0 + 3 * XS];
        barrier(CLK_LOCAL_MEM_FENCE);
        GEN_RW
#endif
        racc += RL + (L == 0 ? RB : 0.0f);
#if WEN
        racc -= eacc * (1.0f / NSUB); eacc = 0.0f;
#endif
        if (n0 == NSAMP) {
            __global float *o = traj + k * 37;
            o[7 + 3 * L] = q0; o[8 + 3 * L] = q1; o[9 + 3 * L] = q2; o[25 + 3 * L] = qd0; o[26 + 3 * L] = qd1; o[27 + 3 * L] = qd2;
            if (L == 0) {
                o[0] = bp0; o[1] = bp1; o[2] = bp2; o[3] = bq0; o[4] = bq1; o[5] = bq2; o[6] = bq3;
                o[19] = bv0; o[20] = bv1; o[21] = bv2; o[22] = bw0; o[23] = bw1; o[24] = bw2;
            }
        }
    }
    xch[XB] = racc;
    barrier(CLK_LOCAL_MEM_FENCE);
#if OCC_PROBE
    if (lid == 0) atomic_fetch_sub_explicit(occ, 1, memory_order_relaxed, memory_scope_device);
#endif
    if (L == 0 && act)
        rew[n] = (xch[xb0] + xch[xb0 + XS] + xch[xb0 + 2 * XS] + xch[xb0 + 3 * XS]) * (1.0f / HZ);
#if SPLIT
#ifndef SPLIT_SCOPE
#define SPLIT_SCOPE 1      /* all-SVM-devices fences: with device scope the host saw the flag before other groups' lines (measured) */
#endif
    /* split mode: rewards / samples go to host-visible buffers; the last work-group to finish (device-scope counter, as
     * k_upd) publishes seqv to the host-visible flag, which the host polls (no clFinish) */
#if SPLIT_SCOPE == 1
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
#elif SPLIT_SCOPE == 2
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_devices);
#else
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
#endif
    barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
    if (lid == 0 && atomic_fetch_add_explicit(scnt, 1, memory_order_acq_rel, memory_scope_device) == (int)get_num_groups(0) - 1) {
        atomic_store_explicit(scnt, 0, memory_order_relaxed, memory_scope_device);
#if SPLIT_SCOPE == 1
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_svm_devices);
#elif SPLIT_SCOPE == 2
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_devices);
#else
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_device);
#endif
        ((volatile __global int *)sflag)[0] = seqv;
    }
#endif
}
#endif /* FO_ILP2 */
#else
/* SRBD: one work-item per sample; nodes = foot forces (N, world) */
#define YS(j) D12(y##j##_); y##j##_0 = Yn[(j) * 12]; y##j##_1 = Yn[(j) * 12 + 1]; y##j##_2 = Yn[(j) * 12 + 2]; y##j##_3 = Yn[(j) * 12 + 3]; \
    y##j##_4 = Yn[(j) * 12 + 4]; y##j##_5 = Yn[(j) * 12 + 5]; y##j##_6 = Yn[(j) * 12 + 6]; y##j##_7 = Yn[(j) * 12 + 7]; \
    y##j##_8 = Yn[(j) * 12 + 8]; y##j##_9 = Yn[(j) * 12 + 9]; y##j##_10 = Yn[(j) * 12 + 10]; y##j##_11 = Yn[(j) * 12 + 11]
#define FB(i) f##i = Bk[0] * y0_##i + Bk[1] * y1_##i + Bk[2] * y2_##i FB3(i) FB4(i) FB5(i) FB6(i) FB7(i) FB8(i)
#if K > 3
#define FB3(i) + Bk[3] * y3_##i
#else
#define FB3(i)
#endif
#if K > 4
#define FB4(i) + Bk[4] * y4_##i
#else
#define FB4(i)
#endif
#if K > 5
#define FB5(i) + Bk[5] * y5_##i
#else
#define FB5(i)
#endif
#if K > 6
#define FB6(i) + Bk[6] * y6_##i
#else
#define FB6(i)
#endif
#if K > 7
#define FB7(i) + Bk[7] * y7_##i
#else
#define FB7(i)
#endif
#if K > 8
#define FB8(i) + Bk[8] * y8_##i
#else
#define FB8(i)
#endif
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void k_srbd_roll(__constant float *P, __global const float *x0, __global const float *Yb, __global const float *Bm,
                 __global const float *sig, __global const float *con, __global const float *pf, __global float *Ys,
                 __global float *rew, __global float *traj, unsigned seed, int it)
{
    const int n = get_global_id(0);
#if OCC_PROBE
    volatile __global atomic_int *occ = (volatile __global atomic_int *)(Ys + (size_t)(NSAMP + 1) * NK);
    if (get_local_id(0) == 0) { int a = atomic_fetch_add_explicit(occ, 1, memory_order_relaxed, memory_scope_device) + 1;
                                atomic_fetch_max_explicit(occ + 1, a, memory_order_relaxed, memory_scope_device); }
#endif
    if (n > NSAMP) return;
    __global float *Yn = Ys + (size_t)n * NK;
    for (int j = 0; j < K; j++)
        for (int i = 0; i < 12; i++) {
            int idx = j * 12 + i;
            float y = Yb[idx];
            if (j > 0 && n < NSAMP) y += sig[it * K + j] * gm_normal(seed, (unsigned)it, (unsigned)n, (unsigned)idx);
            Yn[idx] = y;
        }
#if SRBD_YLOCAL || SRBD_YPRIV
#if SRBD_YLOCAL
    __local float ysl[NK * WG];
#define YV(j, i) ysl[((j) * 12 + (i)) * WG + get_local_id(0)]
#else
    float ysp[NK];
#define YV(j, i) ysp[(j) * 12 + (i)]
#endif
    for (int q = 0; q < NK; q++) YV(0, q) = Yn[q];
#undef FB
#define FB(i) f##i = Bk[0] * YV(0, i) + Bk[1] * YV(1, i) + Bk[2] * YV(2, i) FBV3(i) FBV4(i) FBV5(i) FBV6(i) FBV7(i) FBV8(i)
#define FBVx(j, i) + (K > j ? Bk[(j) < K ? (j) : 0] * YV((j) < K ? (j) : 0, i) : 0.0f)
#define FBV3(i) FBVx(3, i)
#define FBV4(i) FBVx(4, i)
#define FBV5(i) FBVx(5, i)
#define FBV6(i) FBVx(6, i)
#define FBV7(i) FBVx(7, i)
#define FBV8(i) FBVx(8, i)
#elif SRBD_YG
#define FB(i) f##i = Bk[0] * Yn[i] + Bk[1] * Yn[12 + i] + Bk[2] * Yn[24 + i] FBG3(i) FBG4(i) FBG5(i) FBG6(i) FBG7(i) FBG8(i)
#define FBG3(i) FBGx(3, i)
#define FBG4(i) FBGx(4, i)
#define FBG5(i) FBGx(5, i)
#define FBG6(i) FBGx(6, i)
#define FBG7(i) FBGx(7, i)
#define FBG8(i) FBGx(8, i)
#define FBGx(j, i) + (K > j ? Bk[(j) < K ? (j) : 0] * Yn[((j) < K ? (j) : 0) * 12 + i] : 0.0f)
#else
    YS(0); YS(1); YS(2);
#endif
#if K > 3 && !SRBD_YG && !SRBD_YLOCAL && !SRBD_YPRIV
    YS(3);
#endif
#if K > 4 && !SRBD_YG && !SRBD_YLOCAL && !SRBD_YPRIV
    YS(4);
#endif
#if K > 5 && !SRBD_YG && !SRBD_YLOCAL && !SRBD_YPRIV
    YS(5);
#endif
#if K > 6 && !SRBD_YG && !SRBD_YLOCAL && !SRBD_YPRIV
    YS(6);
#endif
#if K > 7 && !SRBD_YG && !SRBD_YLOCAL && !SRBD_YPRIV
    YS(7);
#endif
#if K > 8 && !SRBD_YG && !SRBD_YLOCAL && !SRBD_YPRIV
    YS(8);
#endif
    D3(sp); D4(sq); D3(sv); D3(sw); D12(f); D12(pf); D4(cn);
    sp0 = x0[0]; sp1 = x0[1]; sp2 = x0[2]; sq0 = x0[3]; sq1 = x0[4]; sq2 = x0[5]; sq3 = x0[6];
    sv0 = x0[7]; sv1 = x0[8]; sv2 = x0[9]; sw0 = x0[10]; sw1 = x0[11]; sw2 = x0[12];
    const float DT = PRM(GP_DT);
    float racc = 0.0f, RS;
    for (int k = 0; k < HZ; k++) {
        __global const float *Bk = Bm + k * K, *pk = pf + 12 * k, *ck = con + 4 * k;
        FB(0); FB(1); FB(2); FB(3); FB(4); FB(5); FB(6); FB(7); FB(8); FB(9); FB(10); FB(11);
        pf0 = pk[0]; pf1 = pk[1]; pf2 = pk[2]; pf3 = pk[3]; pf4 = pk[4]; pf5 = pk[5];
        pf6 = pk[6]; pf7 = pk[7]; pf8 = pk[8]; pf9 = pk[9]; pf10 = pk[10]; pf11 = pk[11];
        cn0 = ck[0]; cn1 = ck[1]; cn2 = ck[2]; cn3 = ck[3];
        GEN_SR
        racc += RS;
        if (n == NSAMP) {
            __global float *o = traj + k * 13;
            o[0] = sp0; o[1] = sp1; o[2] = sp2; o[3] = sq0; o[4] = sq1; o[5] = sq2; o[6] = sq3;
            o[7] = sv0; o[8] = sv1; o[9] = sv2; o[10] = sw0; o[11] = sw1; o[12] = sw2;
        }
    }
    rew[n] = racc * (1.0f / HZ);
#if OCC_PROBE
    if (get_local_id(0) == 0) atomic_fetch_sub_explicit(occ, 1, memory_order_relaxed, memory_scope_device);    /* lid 0 never pads */
#endif
}
#endif

/* softmax-weighted node mean. Work-group g: reward statistics (every group, redundantly), weights and partial sums over
 * samples [g CH, (g + 1) CH); the last group to finish (device-scope counter) sums the partials in group order. */
__kernel __attribute__((reqd_work_group_size(UWG, 1, 1)))
void k_upd(__global const float *rew, __global const float *Ys, __global float *part, __global float *Yout,
           int seqv, volatile __global atomic_int *cnt)
{
    __local float red[UWG * 3];
    __local float wl[CH];
    __local int last;
    int lid = get_local_id(0), g = get_group_id(0), ng = get_num_groups(0);
    const int N1 = NSAMP + 1;
    float s = 0.0f, mx = -1e30f;
    for (int i = lid; i < N1; i += UWG) { float r = rew[i]; s += r; mx = fmax(mx, r); }
    red[lid] = s; red[UWG + lid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = UWG / 2; o > 0; o >>= 1) {
        if (lid < o) { red[lid] += red[lid + o]; red[UWG + lid] = fmax(red[UWG + lid], red[UWG + lid + o]); }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mean = red[0] / N1, rmax = red[UWG];
    barrier(CLK_LOCAL_MEM_FENCE);
    float v = 0.0f;
    for (int i = lid; i < N1; i += UWG) { float d = rew[i] - mean; v += d * d; }
    red[2 * UWG + lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = UWG / 2; o > 0; o >>= 1) {
        if (lid < o) red[2 * UWG + lid] += red[2 * UWG + lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float sd = sqrt(red[2 * UWG] / N1);
    float rb, sc;
    if (PRM(GP_UPD) == 0) { rb = rew[NSAMP]; sc = 1.0f / ((sd + 1e-6f) * PRM(GP_TEMP)); }
    else { rb = rmax; sc = 1.0f / PRM(GP_TEMP); }
    float lmax = (rmax - rb) * sc;
    int n0 = g * CH, n1 = min(n0 + CH, N1);
    for (int i = lid; i < CH; i += UWG) wl[i] = (n0 + i < n1) ? exp((rew[n0 + i] - rb) * sc - lmax) : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = lid; j <= NK; j += UWG) {
        float acc = 0.0f;
        if (j < NK) for (int n = n0; n < n1; n++) acc += wl[n - n0] * Ys[(size_t)n * NK + j];
        else for (int n = 0; n < n1 - n0; n++) acc += wl[n];
        part[g * (NK + 1) + j] = acc;
    }
    /* publish, count, the last group finishes */
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
    barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
    if (lid == 0) last = atomic_fetch_add_explicit(cnt, 1, memory_order_acq_rel, memory_scope_device) == ng - 1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!last) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
    volatile __global float *vp = part;
    float S = 0.0f;
    for (int q = 0; q < ng; q++) S += vp[q * (NK + 1) + NK];
    for (int j = lid; j < NK; j += UWG) {
        float a = 0.0f;
        for (int q = 0; q < ng; q++) a += vp[q * (NK + 1) + j];
        Yout[j] = a / S;
    }
    /* Yout = nodes (NK) | mean reward, nominal reward, reward std | sequence flag (int, written last: GMPC wait mode 3) */
    if (lid == 0) { Yout[NK] = mean; Yout[NK + 1] = rew[NSAMP]; Yout[NK + 2] = sd; atomic_store_explicit(cnt, 0, memory_order_relaxed, memory_scope_device); }
    barrier(CLK_GLOBAL_MEM_FENCE);
    if (lid == 0) {
        /* the flag's release fence must cover the host: with memory_scope_device the host (wait mode 3) saw the flag
         * before some 64-B lines of the nodes (GMPC_FLAG_VERIFY: 224 / 720 / 128 stale values at N256 / N512 / N1024).
         * All-SVM-devices scope: 0 stale, byte-equal to the clFinish wait, latency unchanged. -DUPD_SCOPE=0: old */
#ifndef UPD_SCOPE
#define UPD_SCOPE 1
#endif
#if UPD_SCOPE == 1
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
#elif UPD_SCOPE == 2
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_devices);
#else
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
#endif
        ((volatile __global int *)Yout)[NK + 3] = seqv;
    }
}

#ifdef PROBE
/* probe kernels: one model phase each, 16 repetitions, inputs / outputs in global memory (private size, work-group
 * limit, time per call) */
__kernel void k_probe_phase1(__constant float *P, __read_only image2d_t ma, __global const float *in, __global float *out)
{
    int g = get_global_id(0), L = g & 3;
    __global const float *x = in + (g & 255) * 64;
    float R[9], pb[3], v0[6], q[3], qd[3], tg[3], IAo[21], pAo[6];
    UNR for (int i = 0; i < 9; i++) R[i] = x[i];
    UNR for (int i = 0; i < 3; i++) { pb[i] = x[9 + i]; q[i] = x[12 + i]; qd[i] = x[15 + i]; tg[i] = x[18 + i]; }
    UNR for (int i = 0; i < 6; i++) v0[i] = x[21 + i];
    LegW W;
    float acc = 0.0f;
    for (int r = 0; r < 16; r++) {
        fo_leg_phase1(L, P, ma, R, pb, v0, q, qd, tg, 0.01f, &W, IAo, pAo);
        UNR for (int i = 0; i < 21; i++) acc += IAo[i];
        UNR for (int i = 0; i < 6; i++) acc += pAo[i];
        q[0] += 1e-3f * acc;
    }
    UNR for (int k = 0; k < 3; k++) { acc += W.Dinv[k] + W.u[k]; UNR for (int i = 0; i < 6; i++) acc += W.U[k][i] + W.cb[k][i]; }
    out[g] = acc;
}
__kernel void k_probe_solve(__constant float *P, __read_only image2d_t ma, __global const float *in, __global float *out)
{
    int g = get_global_id(0);
    __global const float *x = in + (g & 255) * 64;
    float IA[21], pA[6], a[6];
    UNR for (int i = 0; i < 21; i++) IA[i] = x[i];
    UNR for (int i = 0; i < 6; i++) pA[i] = x[21 + i];
    IA[0] += 1.0f; IA[1] += 1.0f; IA[2] += 1.0f; IA[15] += 10.0f; IA[16] += 10.0f; IA[17] += 10.0f;
    float acc = 0.0f;
    for (int r = 0; r < 16; r++) {
        fo_trunk_solve(IA, pA, a);
        UNR for (int i = 0; i < 6; i++) acc += a[i];
        pA[0] += 1e-3f * acc;
    }
    out[g] = acc;
}
__kernel void k_probe_phase2(__constant float *P, __read_only image2d_t ma, __global const float *in, __global float *out)
{
    int g = get_global_id(0), L = g & 3;
    __global const float *x = in + (g & 255) * 64;
    LegW W; float a0[6], qdd[3];
    UNR for (int k = 0; k < 3; k++) { W.c[k] = x[k]; W.s[k] = x[3 + k]; W.Dinv[k] = x[6 + k]; W.u[k] = x[9 + k];
        UNR for (int i = 0; i < 6; i++) { W.U[k][i] = x[12 + 6 * k + i]; W.cb[k][i] = x[30 + 6 * k + i]; } }
    UNR for (int i = 0; i < 6; i++) a0[i] = x[48 + i];
    float acc = 0.0f;
    for (int r = 0; r < 16; r++) {
        fo_leg_phase2(L, &W, a0, qdd);
        acc += qdd[0] + qdd[1] + qdd[2];
        a0[0] += 1e-3f * acc;
    }
    out[g] = acc;
}
__kernel void k_probe_reward(__constant float *P, __read_only image2d_t ma, __global const float *in, __global float *out)
{
    int g = get_global_id(0), L = g & 3;
    __global const float *x = in + (g & 255) * 64;
    Base B; float q[3];
    UNR for (int i = 0; i < 3; i++) { B.p[i] = x[i]; B.v[i] = x[3 + i]; B.w[i] = x[6 + i]; q[i] = x[13 + i]; }
    UNR for (int i = 0; i < 4; i++) B.q[i] = 0.5f;
    float acc = 0.0f;
    for (int r = 0; r < 16; r++) {
        float R[9], foot[3];
        quat2mat(B.q, R);
        fo_foot_world(L, R, B.p, q, foot);
        acc += fo_reward_leg(L, P, ma, foot, 0.1f * r) + fo_reward_base(P, ma, &B);
        B.p[0] += 1e-3f * acc;
    }
    out[g] = acc;
}
#endif

#if PROBE && FULL
/* split-kernel probes: one generated phase per work-item with its state loaded from / stored to global memory (SoA,
 * stride = global size): what a multi-kernel split would run per substep */
#define GLD(name, i) name = in[(i) * gs + g];
#define GST(i, v) out[(i) * gs + g] = v;
__kernel void k_probe_gp1(__constant float *P, __read_only image2d_t mapa, __global const float *in0, __global float *out)
{
    const int g = get_global_id(0), gs = get_global_size(0), L = g & 3;
    __global const float *in = out;      /* state round-trips through out (in0 unused: the harness's 256 x 64 block) */
    const float SX = L >= 2 ? -1.0f : 1.0f, SY = (L & 1) ? -1.0f : 1.0f;
    const int XB = 0;
    __local float xch[64 * 28];
    float bp0, bp1, bp2, bq0, bq1, bq2, bq3, bv0, bv1, bv2, bw0, bw1, bw2, q0, q1, q2, qd0, qd1, qd2, tg0, tg1, tg2;
    D3(wc); D3(ws); D3(wDi); D3(wu); D6(wU0_); D6(wU1_); D6(wU2_); D6(wcb0_); D6(wcb1_); D6(wcb2_);
    GLD(bp0, 0) GLD(bp1, 1) GLD(bp2, 2) GLD(bq0, 3) GLD(bq1, 4) GLD(bq2, 5) GLD(bq3, 6) GLD(bv0, 7) GLD(bv1, 8) GLD(bv2, 9)
    GLD(bw0, 10) GLD(bw1, 11) GLD(bw2, 12) GLD(q0, 13) GLD(q1, 14) GLD(q2, 15) GLD(qd0, 16) GLD(qd1, 17) GLD(qd2, 18)
    GLD(tg0, 19) GLD(tg1, 20) GLD(tg2, 21)
    bq0 = 1.0f; bp2 = 0.3f; q1 = 0.9f; q2 = -1.8f;
    const float DTS = PRM(GP_DT) / NSUB;
    barrier(CLK_GLOBAL_MEM_FENCE);
    GEN_FO_P1
    /* 48 leg terms + 27 trunk terms out */
    GST(22, wc0) GST(23, wc1) GST(24, wc2) GST(25, ws0) GST(26, ws1) GST(27, ws2) GST(28, wDi0) GST(29, wDi1) GST(30, wDi2)
    GST(31, wu0) GST(32, wu1) GST(33, wu2)
    GST(34, wU0_0) GST(35, wU0_1) GST(36, wU0_2) GST(37, wU0_3) GST(38, wU0_4) GST(39, wU0_5) GST(40, wU1_0) GST(41, wU1_1) GST(42, wU1_2)
    GST(43, wU1_3) GST(44, wU1_4) GST(45, wU1_5) GST(46, wU2_0) GST(47, wU2_1) GST(48, wU2_2) GST(49, wU2_3) GST(50, wU2_4) GST(51, wU2_5)
    GST(52, wcb0_0) GST(53, wcb0_1) GST(54, wcb0_2) GST(55, wcb0_3) GST(56, wcb0_4) GST(57, wcb0_5) GST(58, wcb1_0) GST(59, wcb1_1)
    GST(60, wcb1_2) GST(61, wcb1_3) GST(62, wcb1_4) GST(63, wcb1_5) GST(64, wcb2_0) GST(65, wcb2_1) GST(66, wcb2_2) GST(67, wcb2_3)
    GST(68, wcb2_4) GST(69, wcb2_5)
    for (int i = 0; i < 27; i++) out[(70 + i) * gs + g] = xch[i];
}
__kernel void k_probe_gp2(__constant float *P, __read_only image2d_t mapa, __global const float *in0, __global float *out)
{
    const int g = get_global_id(0), gs = get_global_size(0), L = g & 3;
    __global const float *in = out;
    const float SX = L >= 2 ? -1.0f : 1.0f, SY = (L & 1) ? -1.0f : 1.0f;
    float bp0, bp1, bp2, bq0, bq1, bq2, bq3, bv0, bv1, bv2, bw0, bw1, bw2, q0, q1, q2, qd0, qd1, qd2;
    D3(wc); D3(ws); D3(wDi); D3(wu); D6(wU0_); D6(wU1_); D6(wU2_); D6(wcb0_); D6(wcb1_); D6(wcb2_);
    GLD(bp0, 0) GLD(bp1, 1) GLD(bp2, 2) GLD(bq0, 3) GLD(bq1, 4) GLD(bq2, 5) GLD(bq3, 6) GLD(bv0, 7) GLD(bv1, 8) GLD(bv2, 9)
    GLD(bw0, 10) GLD(bw1, 11) GLD(bw2, 12) GLD(q0, 13) GLD(q1, 14) GLD(q2, 15) GLD(qd0, 16) GLD(qd1, 17) GLD(qd2, 18)
    GLD(wc0, 22) GLD(wc1, 23) GLD(wc2, 24) GLD(ws0, 25) GLD(ws1, 26) GLD(ws2, 27) GLD(wDi0, 28) GLD(wDi1, 29) GLD(wDi2, 30)
    GLD(wu0, 31) GLD(wu1, 32) GLD(wu2, 33)
    GLD(wU0_0, 34) GLD(wU0_1, 35) GLD(wU0_2, 36) GLD(wU0_3, 37) GLD(wU0_4, 38) GLD(wU0_5, 39) GLD(wU1_0, 40) GLD(wU1_1, 41) GLD(wU1_2, 42)
    GLD(wU1_3, 43) GLD(wU1_4, 44) GLD(wU1_5, 45) GLD(wU2_0, 46) GLD(wU2_1, 47) GLD(wU2_2, 48) GLD(wU2_3, 49) GLD(wU2_4, 50) GLD(wU2_5, 51)
    GLD(wcb0_0, 52) GLD(wcb0_1, 53) GLD(wcb0_2, 54) GLD(wcb0_3, 55) GLD(wcb0_4, 56) GLD(wcb0_5, 57) GLD(wcb1_0, 58) GLD(wcb1_1, 59)
    GLD(wcb1_2, 60) GLD(wcb1_3, 61) GLD(wcb1_4, 62) GLD(wcb1_5, 63) GLD(wcb2_0, 64) GLD(wcb2_1, 65) GLD(wcb2_2, 66) GLD(wcb2_3, 67)
    GLD(wcb2_4, 68) GLD(wcb2_5, 69)
    bq0 = 1.0f; wDi0 = wDi1 = wDi2 = 10.0f;
    const float DTS = PRM(GP_DT) / NSUB;
    float IS0 = 1, IS1 = 1, IS2 = 1, IS3 = 0, IS4 = 0, IS5 = 0, IS6 = 0, IS7 = 0, IS8 = 0, IS9 = 0, IS10 = 0, IS11 = 0, IS12 = 0, IS13 = 0,
          IS14 = 0, IS15 = 10, IS16 = 10, IS17 = 10, IS18 = 0, IS19 = 0, IS20 = 0;
    float PS0 = in[70 * gs + g], PS1 = 0, PS2 = 0, PS3 = 0, PS4 = 0, PS5 = 0;
    GEN_FO_P2
    GST(0, bp0) GST(1, bp1) GST(2, bp2) GST(3, bq0) GST(4, bq1) GST(5, bq2) GST(6, bq3) GST(7, bv0) GST(8, bv1) GST(9, bv2)
    GST(10, bw0) GST(11, bw1) GST(12, bw2) GST(13, q0) GST(14, q1) GST(15, q2) GST(16, qd0) GST(17, qd1) GST(18, qd2)
}
#endif
