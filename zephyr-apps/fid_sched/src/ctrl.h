/* Controllers: MPC6 (round5/mpc.py MPCTracker.step + round6/mpc6.py yaw-rate feed-forward; TinyMPC ADMM, 16 states,
 * 4 inputs, N 12, 10 iterations) and FlatTracker (planner/tracker.py). Both evaluate the 1 s cubic-Hermite plan
 * (11 knots at 0 .. 1.0 s, tracker.Plan / hermite). float32. */
#ifndef CTRL_H
#define CTRL_H
#include "mathx.h"
typedef struct { real P[11][3], V[11][3]; real t0; } plan_t;
void plan_eval(const plan_t *pl, real t, real p[3], real v[3], real a[3], real j[3]);
typedef struct {
	real w_prev[3], bias[3], f_est[4], f_est_total[4], zs[11][4], ys[11][4], iz, ixy[2], u_last[4];
	int first, has_fet;
} mpc_t;
void mpc_init(mpc_t *m);
/* p, v world (odometry) (3), R body->world row-major, w body rates, t, yaw_r, yff -> ua[4] in [0, 1] */
void mpc_step(mpc_t *m, const real p[3], const real v[3], const real Rw[9], const real w[3], const plan_t *pl, real t,
              real yaw_r, real yff, real ua[4]);
typedef struct { real iz, ia[2]; } flat_t;
void flat_init(flat_t *f);
void flat_step(flat_t *f, const real p[3], const real v[3], const real Rw[9], const real pr[3], const real vr[3],
               const real ar_in[3], real yaw_r, real yaw_rate_r, const real jr_in[3], real act[4]);
#endif
