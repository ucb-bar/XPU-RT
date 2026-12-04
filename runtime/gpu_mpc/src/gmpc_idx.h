/* gmpc_idx.h: indices of the gmpc parameter vector (shared by the kernels, the C backends and scripts/gmpc_py.py) */
#ifndef GMPC_IDX_H
#define GMPC_IDX_H
/* ------------------------------------------------------------------ runtime parameters (one float array, P[]) */
#define GP_DT 0          /* control tick (s) */
#define GP_NSUB 1        /* physics substeps per tick */
#define GP_H 2           /* horizon (ticks) */
#define GP_HN 3          /* spline nodes - 1 */
#define GP_N 4           /* samples (excluding the mean sample, which is index N) */
#define GP_TEMP 5        /* softmax temperature */
#define GP_MAPN 6        /* heightmap patch n (n x n, [iy][ix]) */
#define GP_MAPRES 7
#define GP_CX 8          /* patch centre, world */
#define GP_CY 9
#define GP_KN 10         /* contact normal stiffness (N/m) */
#define GP_BN 11         /* contact normal damping (N s/m) */
#define GP_MU 12         /* friction coefficient */
#define GP_VEPS 13       /* friction regularisation velocity (m/s) */
#define GP_MEFF 14       /* > 0: linearly implicit contact with this effective mass (kg); 0: explicit */
#define GP_GFREQ 15      /* gait frequency (Hz) */
#define GP_DUTY 16
#define GP_AMP 17
#define GP_HBODY 18
#define GP_VX 19         /* command */
#define GP_WZ 20
#define GP_HC 21         /* cos / sin of the heading target */
#define GP_HS 22
#define GP_T0 23         /* gait time at the plan's state */
#define GP_WGAIT 24
#define GP_WUP 25
#define GP_WYAW 26
#define GP_WVEL 27
#define GP_WW 28
#define GP_WH 29
#define GP_WFH 30
#define GP_JLO0 31       /* joint target ranges: lo0 hi0 lo1 hi1 lo2 hi2 (hip, thigh, calf) */
#define GP_JHI0 32
#define GP_JLO1 33
#define GP_JHI1 34
#define GP_JLO2 35
#define GP_JHI2 36
#define GP_IMPKD 37      /* 1: actuator kd implicit (implicitfast), 0: explicit */
#define GP_PH0 38        /* gait phases per leg FR FL RR RL */
#define GP_PH1 39
#define GP_PH2 40
#define GP_PH3 41
#define GP_UPD 42        /* 0: DIAL (reward - mean sample) / std / temp, 1: MPPI (reward - max) / temp */
#define GP_SEED 43       /* RNG seed (as float bits) */
/* SRBD */
#define GP_SMASS 44
#define GP_SI0 45        /* body inertia about the CoM, body frame: xx yy zz xy xz yz */
#define GP_SI1 46
#define GP_SI2 47
#define GP_SI3 48
#define GP_SI4 49
#define GP_SI5 50
#define GP_SFZMAX 51
#define GP_SQZ 52        /* cost weights: height, vel xy, vel z, roll/pitch, yaw, wx/wy, wz, force reg */
#define GP_SQV 53
#define GP_SQVZ 54
#define GP_SQRP 55
#define GP_SQYAW 56
#define GP_SQW 57
#define GP_SQWZ 58
#define GP_SRF 59
#define GP_SZREF 60
#define GP_SVY 61
#define GP_JLIM 62       /* 1: joint-limit spring-dampers (default), 0: off */
#define GP_COSTV1 63     /* > 0: the round-1 dial_go1 reward (fo_reward_v1*), 0: round 0 (default) */
#define GP_WCLR 64       /* COSTV1 clearance weight (default 400; per plan, not compiled in) */
#define GP_PENMAX 65     /* > 0: cap the contact penetration at this depth (m; controller fix 0.02), 0: off (default) */
#define GP_SLOPEMAX 66   /* > 0: clamp the tangent-plane slope |grad h| to this value (controller option 1.0), 0: off */
#define GP_WTAU 67       /* > 0: COSTV1 copper-loss proxy weight, per 100 W: sum_j R/Kt^2 (tau_j / (G_j eta_g))^2 (gmpc-efficient; CPU / ref only) */
#define GP_WPOS 68       /* > 0: COSTV1 positive mechanical power weight, per 100 W: sum_j max(tau_j qd_j, 0) (gmpc-efficient; CPU / ref only) */
#define GP_GAITDYN 69    /* > 0: GP_GFREQ / GP_DUTY / GP_AMP / GP_HBODY / GP_WVEL are per-plan on the GPU too (gmpc_set_param between
                            plans, e.g. the gmpc_eff gait schedule); 0 (default): compiled in, program byte-identical */
#define GP_NP 72
/* per-plan (dynamic) parameters; every other index is a compile-time constant of the GPU program */
#define GP_DYN_LIST {GP_CX, GP_CY, GP_VX, GP_WZ, GP_HC, GP_HS, GP_T0, GP_SZREF, GP_SVY, GP_WCLR}
#define GP_GAIT_DYN_LIST {GP_GFREQ, GP_DUTY, GP_AMP, GP_HBODY, GP_WVEL}   /* added to the per-plan list when P[GP_GAITDYN] > 0 */

#define G_GRAV (-9.81)

#endif
