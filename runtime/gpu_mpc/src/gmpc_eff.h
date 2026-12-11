/* gmpc_eff.h: opt-in efficiency options for the full-order planner (gmpc-efficient, 2026-12-03; host-side, any backend):
 * a speed-dependent gait schedule (cadence, duty, swing apex), a copper-loss cost weight, a terrain gate that blends every
 * setting back to the default on high-relief terrain, and a stand mode at near-zero command. Port of the riskybird-train
 * studies/loco_hybrid gmpc_planner.py options (--gait_sched gated, --stand_mode 1). Nothing here runs unless the caller
 * uses it; without it plans are unchanged.
 * Use: gmpc_eff_preset(&e, "gated"); open with gmpc_eff_cfg_open(&e, &cfg) applied (GPU: sets GP_GAITDYN so the gait
 * parameters are per-plan); before every plan: in.t0 = gmpc_eff_apply(g, &e, &clk, in.vx, in.wz, in.patch, t). */
#ifndef GMPC_EFF_H
#define GMPC_EFF_H
#include "gmpc.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    int sched;                  /* 1: gait schedule on (f0..ak) */
    float f0, fk, d0, dk, a0, ak;   /* f = f0 + fk |v| (Hz), duty = d0 - dk |v|, apex = a0 + ak |v| (m), clipped */
    float w_tau, w_pos;         /* energy cost weights (per 100 W; CPU backend only, GP_WTAU / GP_WPOS) */
    float gate_r0, gate_r1;     /* terrain gate on the local relief (m); gate_r1 <= 0: no gate */
    float v_stand;              /* > 0: stand (duty 1) while |v| < v_stand and |wz| < 0.15 */
    float d_f, d_duty, d_amp, d_wtau;   /* defaults the gate blends back to (2 Hz, 0.45, the open-time apex, 0) */
} gmpc_eff;
typedef struct { double phi, t, f; int init; } gmpc_eff_clock;
int gmpc_eff_preset(gmpc_eff *e, const char *name);      /* "off", "gated", "ungated", "stand", "<preset>+stand"; 0 ok */
void gmpc_eff_cfg_open(const gmpc_eff *e, gmpc_cfg *c);   /* static parts into the open config */
/* per plan: relief of the patch, gate, schedule, parameters via gmpc_set_param; returns the gait time t0 for the input */
float gmpc_eff_apply(gmpc *g, const gmpc_eff *e, gmpc_eff_clock *clk, float vx, float wz, const float *patch, double t);
float gmpc_eff_relief(const float *patch, int n, float res, float rad);   /* 97th - 3rd percentile within rad of the centre */
#ifdef __cplusplus
}
#endif
#endif
