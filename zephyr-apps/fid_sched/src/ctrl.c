#include "ctrl.h"
extern int mpc_iter_continue(int iters_done);
#ifdef MPC_ITERS_RUNTIME
extern int mpc_iters_rt;
#define MPC_ITERS_RT mpc_iters_rt
#else
#define MPC_ITERS_RT MPC_ITERS
#endif
#include "mpc_consts.h"
#include <string.h>
#define NX 16
#define NU 4

void plan_eval(const plan_t *pl, real tq, real p[3], real v[3], real a[3], real j[3])
{
	real t = tq - pl->t0;
	if (t < 0) t = 0; if (t > R(1.5)) t = R(1.5);
	real tc = t < R(1.0) - R(1e-6) ? t : R(1.0) - R(1e-6);
	int i = 0;   /* searchsorted(tk, tc, right) - 1 on tk = 0.1 k (float32 knots as torch.arange) */
	for (int k = 1; k < 11; k++) if (R(0.1) * (real)k <= tc) i = k;
	if (i > 9) i = 9;
	real t0 = R(0.1) * (real)i, t1 = R(0.1) * (real)(i + 1), h = t1 - t0;
	int beyond = t > R(1.0);
	real x = ((t < R(1.0) ? t : R(1.0)) - t0) / (t1 - t0);
	real x2 = x * x, x3 = x2 * x;
	real h00 = 2 * x3 - 3 * x2 + 1, h10 = x3 - 2 * x2 + x, h01 = -2 * x3 + 3 * x2, h11 = x3 - x2;
	real d00 = 6 * x2 - 6 * x, d10 = 3 * x2 - 4 * x + 1, d01 = -6 * x2 + 6 * x, d11 = 3 * x2 - 2 * x;
	real e00 = 12 * x - 6, e10 = 6 * x - 4, e01 = -12 * x + 6, e11 = 6 * x - 2;
	for (int c = 0; c < 3; c++) {
		real p0 = pl->P[i][c], p1 = pl->P[i + 1][c], v0 = pl->V[i][c], v1 = pl->V[i + 1][c];
		if (beyond) { p[c] = pl->P[10][c] + pl->V[10][c] * (t - R(1.0)); v[c] = pl->V[10][c]; a[c] = 0; j[c] = 0; continue; }
		p[c] = h00 * p0 + h10 * h * v0 + h01 * p1 + h11 * h * v1;
		v[c] = (d00 * p0 + d01 * p1) / h + d10 * v0 + d11 * v1;
		a[c] = (e00 * p0 + e01 * p1) / (h * h) + (e10 * v0 + e11 * v1) / h;
		j[c] = (12 * (p0 - p1)) / (h * h * h) + 6 * (v0 + v1) / (h * h);
	}
}

void mpc_init(mpc_t *m) { memset(m, 0, sizeof *m); m->first = 1; }

/* y (+)= sum_q x_q Mt[q, :] (Mt = M^T row-major, nin x nout): y_i = M_i0 x0 + M_i1 x1 + ... summed in q order starting
 * from the first product (no 0 + ...), so the RVV build (vfmul + vfadd over i, never fused) gives the scalar bits. */
#if defined(__riscv_vector) && !defined(REAL_DOUBLE)
#include <riscv_vector.h>
static void mvt(const float *Mt, int nout, int nin, const real *x, real *y, int acc)
{
	for (int i0 = 0; i0 < nout;) {
		size_t vl = __riscv_vsetvl_e32m2((size_t)(nout - i0));
		vfloat32m2_t yv;
		int q = 0;
		if (acc) yv = __riscv_vle32_v_f32m2(y + i0, vl);
		else { yv = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(Mt + i0, vl), x[0], vl); q = 1; }
		for (; q < nin; q++) yv = __riscv_vfadd_vv_f32m2(yv, __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(Mt + q * nout + i0, vl), x[q], vl), vl);
		__riscv_vse32_v_f32m2(y + i0, yv, vl);
		i0 += (int)vl;
	}
}
#else
static void mvt(const float *Mt, int nout, int nin, const real *x, real *y, int acc)
{
	for (int i = 0; i < nout; i++) {
		int q = 0; real s;
		if (acc) s = y[i]; else { s = Mt[i] * x[0]; q = 1; }
		for (; q < nin; q++) s += Mt[q * nout + i] * x[q];
		y[i] = s;
	}
}
#endif

void mpc_step(mpc_t *m, const real p[3], const real v[3], const real Rw[9], const real w[3], const plan_t *pl, real t,
              real yaw_r, real yff, real ua[4])
{
	const int N = MPC_N;
	real c = x_cos(yaw_r), s = x_sin(yaw_r);
	/* Rrel = Rz^T R */
	real Rr[9];
	for (int k = 0; k < 3; k++) { Rr[0 * 3 + k] = c * Rw[k] + s * Rw[3 + k]; Rr[1 * 3 + k] = -s * Rw[k] + c * Rw[3 + k]; Rr[2 * 3 + k] = Rw[6 + k]; }
	real tr = (Rr[0] + Rr[4] + Rr[8] - 1) / 2; if (tr > 1) tr = 1; if (tr < -1) tr = -1;
	real ang = x_acos(tr);
	real vee[3] = {Rr[7] - Rr[5], Rr[2] - Rr[6], Rr[3] - Rr[1]}, th[3];
	real sa = x_sin(ang); if (sa < R(1e-6)) sa = R(1e-6);
	for (int k = 0; k < 3; k++) th[k] = ang < R(1e-4) ? R(0.5) * vee[k] : vee[k] * (ang / (2 * sa));
	real Xref[MPC_N][NX], P0[3];
	real Ah[MPC_N][3];
	for (int k = 0; k < N; k++) {
		real pr[3], vr[3], ar[3], jr[3];
		plan_eval(pl, t + (real)k * MPC_MDT, pr, vr, ar, jr);
		if (k == 0) for (int q = 0; q < 3; q++) P0[q] = pr[q];
		real dp[3] = {pr[0] - p[0], pr[1] - p[1], pr[2] - p[2]};
		/* world -> heading frame: Rz^T x */
		Xref[k][0] = c * dp[0] + s * dp[1]; Xref[k][1] = -s * dp[0] + c * dp[1]; Xref[k][2] = dp[2];
		Xref[k][6] = c * vr[0] + s * vr[1]; Xref[k][7] = -s * vr[0] + c * vr[1]; Xref[k][8] = vr[2];
		Ah[k][0] = c * ar[0] + s * ar[1]; Ah[k][1] = -s * ar[0] + c * ar[1]; Ah[k][2] = ar[2];
	}
	m->iz += MPC_KI * MPC_DT * (P0[2] - p[2]); if (m->iz > 2) m->iz = 2; if (m->iz < -2) m->iz = -2;
	real e0 = P0[0] - p[0], e1 = P0[1] - p[1];
	real ex = c * e0 + s * e1, ey = -s * e0 + c * e1;
	m->ixy[0] += MPC_KI_XY * MPC_DT * ex; m->ixy[1] += MPC_KI_XY * MPC_DT * ey;
	for (int q = 0; q < 2; q++) { if (m->ixy[q] > 2) m->ixy[q] = 2; if (m->ixy[q] < -2) m->ixy[q] = -2; }
	real Uref[MPC_N - 1][NU];
	for (int k = 0; k < N; k++) {
		real an = x_sqrt(Ah[k][0] * Ah[k][0] + Ah[k][1] * Ah[k][1] + Ah[k][2] * Ah[k][2]); if (an < R(1e-6)) an = R(1e-6);
		real sc = MPC_A_FF_MAX / an; if (sc > 1) sc = 1;
		for (int q = 0; q < 3; q++) Ah[k][q] *= sc;
		Ah[k][2] += m->iz; Ah[k][0] += m->ixy[0]; Ah[k][1] += m->ixy[1];
		real t3[3] = {-Ah[k][1] / MPC_GRAV, Ah[k][0] / MPC_GRAV, yff * ((real)k * MPC_MDT)};
		if (t3[2] > R(0.5)) t3[2] = R(0.5); if (t3[2] < R(-0.5)) t3[2] = R(-0.5);
		for (int q = 0; q < 3; q++) { real z = t3[q]; if (z > R(0.7)) z = R(0.7); if (z < R(-0.7)) z = R(-0.7); Xref[k][3 + q] = z; }
		Xref[k][9] = 0; Xref[k][10] = 0; Xref[k][11] = yff;
		real fr = (MPC_M_NOM * (MPC_GRAV + Ah[k][2])) / 4 / MPC_FMAX - MPC_U_HOVER;
		for (int q = 0; q < 4; q++) { Xref[k][12 + q] = fr; if (k < N - 1) Uref[k][q] = fr; }
	}
	/* torque-disturbance observer */
	if (MPC_W_OBS > 0) {
		real am[3], amod[3] = {0, 0, 0};
		for (int q = 0; q < 3; q++) am[q] = (w[q] - m->w_prev[q]) / MPC_DT;
		if (m->has_fet) mvt(MalphaT, 3, 4, m->f_est_total, amod, 0);
		real upd = m->first ? 0 : 1;
		for (int q = 0; q < 3; q++) m->bias[q] = m->bias[q] + MPC_W_OBS * upd * ((am[q] - amod[q]) - m->bias[q]);
		m->first = 0;
	}
	for (int q = 0; q < 3; q++) m->w_prev[q] = w[q];
	real x0[NX];
	for (int q = 0; q < 3; q++) { x0[q] = 0; x0[3 + q] = th[q]; x0[9 + q] = w[q]; }
	x0[6] = c * v[0] + s * v[1]; x0[7] = -s * v[0] + c * v[1]; x0[8] = v[2];
	for (int q = 0; q < 4; q++) x0[12 + q] = m->f_est[q];
	if (MPC_DELAY > 0) {
		real y[NX], yu[NX];
		mvt(AdT, NX, NX, x0, y, 0); mvt(BdT, NX, NU, m->u_last, yu, 0);
		for (int q = 0; q < NX; q++) x0[q] = y[q] + yu[q];
	}
	/* ADMM: q = -Q xref (Q diagonal), r = -R uref - rho (z - y), pN = -P xref_N */
	real qv[MPC_N][NX], rl0[MPC_N - 1][NU], pN[NX];
	for (int k = 0; k < N; k++) for (int q = 0; q < NX; q++) qv[k][q] = -(Q[q * NX + q] * Xref[k][q]);
	for (int k = 0; k < N - 1; k++) for (int q = 0; q < NU; q++) rl0[k][q] = -(R[q * NU + q] * Uref[k][q]);
	mvt(PT, NX, NX, Xref[N - 1], pN, 0); for (int q = 0; q < NX; q++) pN[q] = -pN[q];
	real (*zs)[NU] = m->zs, (*ys)[NU] = m->ys;
	real us[MPC_N - 1][NU], d[MPC_N - 1][NU];
	for (int it = 0; ; it++) {
		real r[MPC_N - 1][NU], pk[NX];
		for (int k = 0; k < N - 1; k++) for (int q = 0; q < NU; q++) r[k][q] = rl0[k][q] - MPC_RHO * (zs[k][q] - ys[k][q]);
		for (int q = 0; q < NX; q++) pk[q] = pN[q];
		for (int k = N - 2; k >= 0; k--) {
			real tmp[NU];   /* (pk B + r) Quu_inv^T */
			mvt(B, NU, NX, pk, tmp, 0);
			for (int u = 0; u < NU; u++) tmp[u] = tmp[u] + r[k][u];
			mvt(QuuT, NU, NU, tmp, d[k], 0);
			real np_[NX], s2[NX];   /* pk AmBKt^T - r K + q */
			mvt(AmBK, NX, NX, pk, np_, 0);
			mvt(K, NX, NU, r[k], s2, 0);
			for (int i = 0; i < NX; i++) np_[i] = np_[i] - s2[i] + qv[k][i];
			for (int i = 0; i < NX; i++) pk[i] = np_[i];
		}
		real x[NX];
		for (int q = 0; q < NX; q++) x[q] = x0[q];
		for (int k = 0; k < N - 1; k++) {
			real ku[NU];
			mvt(KT, NU, NX, x, ku, 0);
			for (int u = 0; u < NU; u++) us[k][u] = -ku[u] - d[k][u];
			real xn[NX];
			mvt(AT, NX, NX, x, xn, 0);
			mvt(BT, NX, NU, us[k], xn, 1);
			for (int i = 0; i < NX; i++) x[i] = xn[i];
		}
		for (int k = 0; k < N - 1; k++)
			for (int u = 0; u < NU; u++) {
				real zz = us[k][u] + ys[k][u];
				if (zz < MPC_UMIN) zz = MPC_UMIN; if (zz > MPC_UMAX) zz = MPC_UMAX;
				zs[k][u] = zz; ys[k][u] = ys[k][u] + us[k][u] - zz;
			}
		if (!mpc_iter_continue(it + 1)) break;   /* anytime: the runtime decides per iteration */
	}
	real u0[NU];
	for (int u = 0; u < NU; u++) u0[u] = zs[0][u];
	for (int k = 0; k < N - 2; k++) for (int u = 0; u < NU; u++) { zs[k][u] = zs[k + 1][u]; ys[k][u] = ys[k + 1][u]; }
	/* last slot keeps its value (warm start shift duplicates the last) */
	for (int u = 0; u < NU; u++) m->u_last[u] = u0[u];
	for (int u = 0; u < NU; u++) m->f_est[u] = MPC_A_M * m->f_est[u] + (1 - MPC_A_M) * u0[u];
	if (MPC_W_OBS > 0) {
		real comp[NU]; mvt(MpinvT, NU, 3, m->bias, comp, 0);
		for (int u = 0; u < NU; u++) u0[u] = u0[u] - comp[u];
		if (!m->has_fet) { for (int u = 0; u < NU; u++) m->f_est_total[u] = 0; m->has_fet = 1; }
		for (int u = 0; u < NU; u++) m->f_est_total[u] = MPC_A_M * m->f_est_total[u] + (1 - MPC_A_M) * u0[u];
	}
	for (int u = 0; u < NU; u++) ua[u] = u0[u] + MPC_U_HOVER;
	if (MPC_TILT_COMP) {
		real cm = (ua[0] + ua[1] + ua[2] + ua[3]) / 4, r22 = Rw[8] > R(0.6) ? Rw[8] : R(0.6), mx;
		for (int u = 0; u < NU; u++) ua[u] = ua[u] - cm + cm / r22;
		mx = ua[0]; for (int u = 1; u < NU; u++) if (ua[u] > mx) mx = ua[u];
		mx -= 1; if (mx < 0) mx = 0;
		for (int u = 0; u < NU; u++) ua[u] -= mx;
	}
	for (int u = 0; u < NU; u++) { if (ua[u] < 0) ua[u] = 0; if (ua[u] > 1) ua[u] = 1; }
}

void flat_init(flat_t *f) { memset(f, 0, sizeof *f); }

void flat_step(flat_t *f, const real p[3], const real v[3], const real Rw[9], const real pr[3], const real vr[3],
               const real ar_in[3], real yaw_r, real yaw_rate_r, const real jr_in[3], real act[4])
{
	const real KP = 7, KD = 4, KI = R(1.5), KR = 9, KYAW = 3, J_MAX = 20, A_FF_MAX = 8, G = R(9.81), M_NOM = R(0.0607);
	const real T_MAX = R(1.42) * R(0.0585) * R(9.81), TAN_TILT = R(1.19175359), RM[3] = {7, 7, 3}, DT = R(0.02);
	real ep[3], ev[3], ar[3], a[3], fv[3];
	for (int i = 0; i < 3; i++) { ep[i] = pr[i] - p[i]; ev[i] = vr[i] - v[i]; }
	real an = x_sqrt(ar_in[0] * ar_in[0] + ar_in[1] * ar_in[1] + ar_in[2] * ar_in[2]); if (an < R(1e-6)) an = R(1e-6);
	real sc = A_FF_MAX / an; if (sc > 1) sc = 1;
	for (int i = 0; i < 3; i++) ar[i] = ar_in[i] * sc;
	f->iz += KI * DT * ep[2]; if (f->iz > 2) f->iz = 2; if (f->iz < -2) f->iz = -2;
	for (int i = 0; i < 3; i++) {
		real e1 = ep[i] < R(-1.5) ? R(-1.5) : (ep[i] > R(1.5) ? R(1.5) : ep[i]);
		real e2 = ev[i] < -3 ? -3 : (ev[i] > 3 ? 3 : ev[i]);
		a[i] = ar[i] + KP * e1 + KD * e2;
	}
	a[2] += f->iz;
	for (int i = 0; i < 3; i++) fv[i] = a[i] + (i == 2 ? G : 0);
	if (fv[2] < R(0.3) * G) fv[2] = R(0.3) * G;
	real fh = x_hypot(fv[0], fv[1]); if (fh < R(1e-6)) fh = R(1e-6);
	real lim = fv[2] * TAN_TILT, k = lim / fh; if (k > 1) k = 1;
	fv[0] *= k; fv[1] *= k;
	real b3[3] = {Rw[2], Rw[5], Rw[8]};
	real T = M_NOM * (fv[0] * b3[0] + fv[1] * b3[1] + fv[2] * b3[2]); if (T < 0) T = 0;
	real fn = x_sqrt(fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2]), zd[3] = {fv[0] / fn, fv[1] / fn, fv[2] / fn};
	real ax[3] = {b3[1] * zd[2] - b3[2] * zd[1], b3[2] * zd[0] - b3[0] * zd[2], b3[0] * zd[1] - b3[1] * zd[0]};
	real sn = x_sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]), cs = b3[0] * zd[0] + b3[1] * zd[1] + b3[2] * zd[2];
	real ang = x_atan2(sn, cs), snc = sn > R(1e-9) ? sn : R(1e-9), ew[3], eb[3], wc[3];
	for (int i = 0; i < 3; i++) ew[i] = ax[i] / snc * ang;
	for (int i = 0; i < 3; i++) eb[i] = Rw[0 * 3 + i] * ew[0] + Rw[1 * 3 + i] * ew[1] + Rw[2 * 3 + i] * ew[2];
	real psi = x_atan2(Rw[3], Rw[0]);
	const real PI = R(3.14159265358979), TPI = R(6.28318530717959);
	real ey = yaw_r - psi + PI; ey = ey - TPI * (real)(int)(ey / TPI); if (ey < 0) ey += TPI; ey -= PI;   /* torch.remainder */
	/* KI_ATT = 0: ia stays 0 */
	for (int i = 0; i < 3; i++) wc[i] = KR * eb[i] + (i < 2 ? f->ia[i] : 0);
	/* jerk feed-forward */
	real jn = x_sqrt(jr_in[0] * jr_in[0] + jr_in[1] * jr_in[1] + jr_in[2] * jr_in[2]); if (jn < R(1e-6)) jn = R(1e-6);
	real js = J_MAX / jn; if (js > 1) js = 1;
	real jr[3] = {jr_in[0] * js, jr_in[1] * js, jr_in[2] * js}, zj = zd[0] * jr[0] + zd[1] * jr[1] + zd[2] * jr[2];
	real zdot[3] = {(jr[0] - zd[0] * zj) / fn, (jr[1] - zd[1] * zj) / fn, (jr[2] - zd[2] * zj) / fn};
	real cz[3] = {zd[1] * zdot[2] - zd[2] * zdot[1], zd[2] * zdot[0] - zd[0] * zdot[2], zd[0] * zdot[1] - zd[1] * zdot[0]};
	for (int i = 0; i < 2; i++) wc[i] += Rw[0 * 3 + i] * cz[0] + Rw[1 * 3 + i] * cz[1] + Rw[2 * 3 + i] * cz[2];
	real wz = KYAW * ey + yaw_rate_r;
	for (int i = 0; i < 3; i++) wc[i] += Rw[2 * 3 + i] * wz;
	real a0 = 2 * T / T_MAX - 1; if (a0 > 1) a0 = 1; if (a0 < -1) a0 = -1;
	act[0] = a0;
	for (int i = 0; i < 3; i++) { real q = wc[i] / RM[i]; if (q > 1) q = 1; if (q < -1) q = -1; act[i + 1] = q; }
}
