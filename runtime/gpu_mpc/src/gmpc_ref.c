/* gmpc_ref.c (maps: n x n x 8, see gmpc_model.h hmap): scalar reference rollouts of the gmpc models (build with -DREAL=double for the MuJoCo validation, or
 * -DREAL=float to check the GPU / NEON builds). ctypes entry points; no state between calls. */
#include <string.h>
#include "gmpc_model.h"

/* one physics step of the full-order model; x: qpos (19) | qvel (18) in MuJoCo order; tgt: 12 joint targets */
static void fo_step(const float *P, const float *maps, REAL *x, const REAL *tgt, REAL dts, REAL *fn)
{
    Base B;
    for (int i = 0; i < 3; i++) { B.p[i] = x[i]; B.v[i] = x[19 + i]; B.w[i] = x[22 + i]; }
    for (int i = 0; i < 4; i++) B.q[i] = x[3 + i];
    REAL R[9], v0[6], IA[21], pA[6], a0[6];
    fo_base_frame(&B, R, v0);
    fo_trunk_init(v0, IA, pA);
    LegW W[4];
    for (int L = 0; L < 4; L++) {
        REAL IAo[21], pAo[6];
        fo_leg_phase1(L, P, maps, R, B.p, v0, x + 7 + 3 * L, x + 25 + 3 * L, tgt + 3 * L, dts, &W[L], IAo, pAo);
        for (int i = 0; i < 21; i++) IA[i] += IAo[i];
        for (int i = 0; i < 6; i++) pA[i] += pAo[i];
        if (fn) fn[L] = W[L].fn;
    }
    fo_trunk_solve(IA, pA, a0);
    REAL qdd[12];
    for (int L = 0; L < 4; L++) fo_leg_phase2(L, &W[L], a0, qdd + 3 * L);
    fo_base_integrate(&B, R, v0 + 3, a0, dts);
    for (int i = 0; i < 3; i++) { x[i] = B.p[i]; x[19 + i] = B.v[i]; x[22 + i] = B.w[i]; }
    for (int i = 0; i < 4; i++) x[3 + i] = B.q[i];
    for (int j = 0; j < 12; j++) { x[25 + j] += dts * qdd[j]; x[7 + j] += dts * x[25 + j]; }
}

static REAL fo_reward(const float *P, const float *maps, const REAL *x, REAL t)
{
    Base B;
    for (int i = 0; i < 3; i++) { B.p[i] = x[i]; B.v[i] = x[19 + i]; B.w[i] = x[22 + i]; }
    for (int i = 0; i < 4; i++) B.q[i] = x[3 + i];
    if (P[GP_COSTV1] > 0) return fo_reward_v1(P, maps, maps + 4, &B, x + 7, t);
    REAL r = fo_reward_base(P, maps + 4, &B), R[9];
    quat2mat(B.q, R);
    for (int L = 0; L < 4; L++) {
        REAL foot[3];
        fo_foot_world(L, R, B.p, x + 7 + 3 * L, foot);
        r += fo_reward_leg(L, P, maps, foot, t);
    }
    return r;
}

/* rollout of H ticks. act: H x 12 actions in [-1, 1] (mode 0) or joint targets (mode 1).
 * out: xs (H x 37 states after each tick), rew (H rewards), fn (H x 4 normal forces, last substep). */
int fo_rollout(const float *P, const float *maps, const REAL *x0, const REAL *act, int H, int mode, REAL *xs, REAL *rew, REAL *fn)
{
    int nsub = (int)P[GP_NSUB];
    REAL dts = (REAL)P[GP_DT] / nsub, x[37], tgt[12];
    memcpy(x, x0, sizeof x);
    for (int k = 0; k < H; k++) {
        for (int j = 0; j < 12; j++) tgt[j] = mode ? act[12 * k + j] : fo_target(P, j % 3, act[12 * k + j]);
        REAL e = 0;
        for (int s = 0; s < nsub; s++) {
            if (P[GP_WTAU] > 0 || P[GP_WPOS] > 0) e += fo_energy(P, tgt, x + 7, x + 25);     /* gmpc-efficient, opt-in */
            fo_step(P, maps, x, tgt, dts, fn ? fn + 4 * k : 0);
        }
        memcpy(xs + 37 * k, x, sizeof x);
        if (rew) {
            rew[k] = fo_reward(P, maps, x, (REAL)P[GP_T0] + (k + 1) * (REAL)P[GP_DT]);
            if (P[GP_WTAU] > 0 || P[GP_WPOS] > 0) rew[k] -= e / nsub;
        }
    }
    return 0;
}

/* SRBD rollout: x0 = p(3) q(4) v(3) w(3); f: H x 12 raw forces; con: H x 4 contact flags; pf: H x 12 foot positions */
int srbd_rollout(const float *P, const REAL *x0, const REAL *f, const float *con, const float *pf, int H, REAL *xs, REAL *rew)
{
    Srb S;
    for (int i = 0; i < 3; i++) { S.p[i] = x0[i]; S.v[i] = x0[7 + i]; S.w[i] = x0[10 + i]; }
    for (int i = 0; i < 4; i++) S.q[i] = x0[3 + i];
    for (int k = 0; k < H; k++) {
        REAL ff[12];
        for (int i = 0; i < 12; i++) ff[i] = f[12 * k + i];
        for (int i = 0; i < 4; i++) srbd_clip(P, ff + 3 * i, (REAL)con[4 * k + i]);
        REAL pv[12];
        for (int i = 0; i < 12; i++) pv[i] = pf[12 * k + i];
        srbd_step(P, &S, ff, pv, (REAL)P[GP_DT]);
        rew[k] = srbd_reward(P, &S, ff);
        REAL *o = xs + 13 * k;
        for (int i = 0; i < 3; i++) { o[i] = S.p[i]; o[7 + i] = S.v[i]; o[10 + i] = S.w[i]; }
        for (int i = 0; i < 4; i++) o[3 + i] = S.q[i];
    }
    return 0;
}

float gm_normal_c(unsigned seed, unsigned it, unsigned n, unsigned j) { return gm_normal(seed, it, n, j); }
