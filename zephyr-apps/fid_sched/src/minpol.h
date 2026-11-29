/* Minimal map-free racing policy (minimal/minpol.py MinimalRacer, law "cubic", no repulsion, no learned residual):
 * mp_frame() per detector frame, mp_step() per control step (50 Hz). Fixed sizes, no malloc. */
#ifndef MINPOL_H
#define MINPOL_H
#include "mathx.h"
#define MP_MAXDET 8
#define MP_MAXTRK 10
#define MP_MAXMEM 16
typedef struct {
	real v_max, v_min, through, yaw_max_rate, yaw_tau, yaw_err_max, search_rate, search_after, sweep_max;
	real assoc, lost_t, lost_far, coast_t, mem_t, mem_r, trk_t; int trk_max;
	real tau_f, w_partial, face_w, wq_lo, wq_hi, pass_lat, z_min, tau_v, d_max, z_lo, z_hi;
	int confirm; real pend_t, v_pass, v_noface, yaw_lead, turn_min, pause_t; int sel_size; real w_dist;
	real switch_f, switch_ang, a_max, t_min, v_cruise, w_ref;
} mp_cfg_t;
typedef struct { int mask; real x[4], y[4]; int src; } mp_det_t;      /* normalised undistorted corners */
typedef struct { real c[3], n[3]; int full; real t_seen; int k; real score; int src; real sw, swc[3], swn[3], t_upd; } mp_trk_t;
typedef struct {
	mp_cfg_t C; real W0, H0;
	int has_tgt; mp_trk_t tgt; mp_trk_t trk[MP_MAXTRK]; int ntrk;
	real mem_c[MP_MAXMEM][3], mem_n[MP_MAXMEM][3], mem_t[MP_MAXMEM]; int nmem;
	real t_pass; int has_psi_pass; real psi_pass; real sdir; int phase; real turn;
	int n_pass, n_lock, n_drop, n_cands, mode;
} mp_t;
typedef struct { real vd[3], yaw_r, rate; int mode; real P[10][3], V[10][3]; } mp_out_t;
void mp_default_cfg(mp_cfg_t *c);
void mp_init(mp_t *m, const mp_cfg_t *c, real W0, real H0);
void mp_frame(mp_t *m, real t, const mp_det_t *dets, int nd, const real Rwb[9], const real p_odom[3]);
void mp_step(mp_t *m, real t, const real p[3], const real v[3], const real Rwb[9], real h, mp_out_t *o);
void mp_cubic_trk(mp_t *m, const real p[3], const real v[3], const mp_trk_t *tg, mp_out_t *o);  /* bench: the cubic alone */
#endif
