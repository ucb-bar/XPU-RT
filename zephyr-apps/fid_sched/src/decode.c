#include "decode.h"
static const int EDGES[4][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}};
typedef struct { int n; real x[DEC_MAXPK], y[DEC_MAXPK], s[DEC_MAXPK]; } pk_t;
static pk_t PK[DEC_NC];
static float HM[DEC_H * DEC_W];
#define MAXC (4 * DEC_MAXPK * DEC_MAXPK)
static real CS[MAXC]; static short CA[MAXC], CB[MAXC], CEa[MAXC], CEb[MAXC]; static short ORD[MAXC];

static real sigm(float x) { return R(1.0) / (R(1.0) + x_exp(-(real)x)); }

/* sigmoid evaluated lazily: only pixels whose logit passes a (conservative) threshold pre-test and their 3x3
 * neighbourhoods; every comparison is still made on the same float sigmoid values as a full-map evaluation, so the
 * peaks are bit-identical to the dense version (DECODE_DENSE). */
static unsigned char HAS[DEC_H * DEC_W];
static float hm(const float *raw, int i)
{
#ifdef DECODE_DENSE
	(void)raw; return HM[i];
#else
	if (!HAS[i]) { HM[i] = (float)sigm(raw[i]); HAS[i] = 1; }
	return HM[i];
#endif
}

static void peaks(const float *raw, real thr, pk_t *P)
{
	const int H = DEC_H, W = DEC_W;
	float lt = -1e30f;     /* logit pre-test (dense build: none) */
#ifdef DECODE_DENSE
	for (int i = 0; i < H * W; i++) HM[i] = (float)sigm(raw[i]);
#else
	for (int i = 0; i < H * W; i++) HAS[i] = 0;
	if (thr > R(0) && thr < R(1)) {   /* largest logit with sigm(logit) <= thr (bisection), minus a margin */
		real lo = R(-30), hi = R(30);
		for (int it = 0; it < 40; it++) { real mid = R(0.5) * (lo + hi); if (sigm((float)mid) > thr) hi = mid; else lo = mid; }
		lt = (float)lo - 0.01f;
	}
#endif
	int cy[DEC_H * DEC_W / 4 + 64]; int nc = 0;   /* candidate local maxima (row-major order) */
	float cv[DEC_H * DEC_W / 4 + 64];
	for (int y = 0; y < H; y++)
		for (int x = 0; x < W; x++) {
			if (!(raw[y * W + x] > lt)) continue;
			float h = hm(raw, y * W + x);
			if (!(h > (float)thr)) continue;
			float mx = h;
			for (int dy = -1; dy <= 1; dy++)
				for (int dx = -1; dx <= 1; dx++) {
					int yy = y + dy, xx = x + dx;
					if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
					float hn = hm(raw, yy * W + xx);
					if (hn > mx) mx = hn;
				}
			if (h >= mx && nc < (int)(sizeof cy / sizeof cy[0])) { cy[nc] = y * W + x; cv[nc] = h; nc++; }
		}
	/* top DEC_MAXPK by value (stable: ties keep row-major order) */
	P->n = 0;
	char used[sizeof cy / sizeof cy[0]];
	for (int i = 0; i < nc; i++) used[i] = 0;
	for (int k = 0; k < DEC_MAXPK && k < nc; k++) {
		int b = -1;
		for (int i = 0; i < nc; i++) if (!used[i] && (b < 0 || cv[i] > cv[b])) b = i;
		used[b] = 1;
		int y = cy[b] / W, x = cy[b] % W;
		int y0 = y > 0 ? y - 1 : 0, y1 = y + 2 < H ? y + 2 : H, x0 = x > 0 ? x - 1 : 0, x1 = x + 2 < W ? x + 2 : W;
		float ws = 0, wx = 0, wy = 0;
		for (int yy = y0; yy < y1; yy++)
			for (int xx = x0; xx < x1; xx++) { float h = hm(raw, yy * W + xx); ws += h; wx += h * (float)xx; wy += h * (float)yy; }
		P->x[P->n] = (real)(wx / ws); P->y[P->n] = (real)(wy / ws); P->s[P->n] = (real)hm(raw, y * W + x); P->n++;
	}
}

static int paf_score(const float *f0, const float *f1, real ax, real ay, real bx, real by, real *score)
{
	real dx = bx - ax, dy = by - ay, L = x_hypot(dx, dy);
	if (L < R(1e-6)) { *score = 0; return 0; }
	real ux = dx / L, uy = dy / L;
	int n = (int)L; if ((real)n < L) n++;
	if (n < 5) n = 5;
	real step = R(1.0) / (real)(n - 1), sum = 0; int good = 0;
	for (int i = 0; i < n; i++) {
		real t = i == n - 1 ? R(1.0) : (real)i * step;
		int xs = (int)x_rint(ax + t * dx), ys = (int)x_rint(ay + t * dy);
		if (xs < 0) xs = 0; if (xs > DEC_W - 1) xs = DEC_W - 1;
		if (ys < 0) ys = 0; if (ys > DEC_H - 1) ys = DEC_H - 1;
		real v = (real)f0[ys * DEC_W + xs] * ux + (real)f1[ys * DEC_W + xs] * uy;
		sum += v; good += v > R(0.2);
	}
	*score = sum / (real)n;
	return (real)good / (real)n > R(0.6);
}

int gate_decode(const float *out, real thr, real paf_thr, dec_gate_t *gates)
{
	const int HW = DEC_H * DEC_W;
	for (int j = 0; j < DEC_NC; j++) peaks(out + j * HW, thr, &PK[j]);
	int nc = 0;
	for (int e = 0; e < 4; e++) {
		int a = EDGES[e][0], b = EDGES[e][1];
		const float *f0 = out + (4 + 2 * e) * HW, *f1 = out + (5 + 2 * e) * HW;
		for (int ia = 0; ia < PK[a].n; ia++)
			for (int ib = 0; ib < PK[b].n; ib++) {
				real s; int ok = paf_score(f0, f1, PK[a].x[ia], PK[a].y[ia], PK[b].x[ib], PK[b].y[ib], &s);
				if (ok && s > paf_thr) {
					CS[nc] = s + R(0.1) * (PK[a].s[ia] + PK[b].s[ib]); CEa[nc] = a; CA[nc] = ia; CEb[nc] = b; CB[nc] = ib; nc++;
				}
			}
	}
	/* stable sort by descending score (insertion sort) */
	for (int i = 0; i < nc; i++) {
		int j = i; ORD[i] = i;
		while (j > 0 && CS[ORD[j - 1]] < CS[i]) { ORD[j] = ORD[j - 1]; j--; }
		ORD[j] = i;
	}
	/* groups: per corner type the peak index or -1; gid[type][peak] */
	static signed char gid[DEC_NC][DEC_MAXPK];
	static short grp[MAXC][DEC_NC]; static char alive[MAXC];
	for (int j = 0; j < DEC_NC; j++) for (int i = 0; i < DEC_MAXPK; i++) gid[j][i] = -1;
	int ng = 0;
	/* group ids can exceed 127 only with > 127 groups; MAXC groups bound, use short map */
	static short gmap[DEC_NC][DEC_MAXPK];
	for (int j = 0; j < DEC_NC; j++) for (int i = 0; i < DEC_MAXPK; i++) gmap[j][i] = -1;
	(void)gid;
	for (int q = 0; q < nc; q++) {
		int c = ORD[q], A0 = CEa[c], A1 = CA[c], B0 = CEb[c], B1 = CB[c];
		int ga = gmap[A0][A1], gb = gmap[B0][B1];
		if (ga < 0 && gb < 0) {
			for (int j = 0; j < DEC_NC; j++) grp[ng][j] = -1;
			grp[ng][A0] = A1; grp[ng][B0] = B1; alive[ng] = 1;
			gmap[A0][A1] = gmap[B0][B1] = ng; ng++;
		} else if (ga >= 0 && gb < 0) {
			if (grp[ga][B0] < 0) { grp[ga][B0] = B1; gmap[B0][B1] = ga; }
		} else if (gb >= 0 && ga < 0) {
			if (grp[gb][A0] < 0) { grp[gb][A0] = A1; gmap[A0][A1] = gb; }
		} else if (ga != gb) {
			int clash = 0;
			for (int j = 0; j < DEC_NC; j++) if (grp[ga][j] >= 0 && grp[gb][j] >= 0) clash = 1;
			if (!clash) {
				for (int j = 0; j < DEC_NC; j++) if (grp[gb][j] >= 0) { grp[ga][j] = grp[gb][j]; gmap[j][grp[gb][j]] = ga; }
				alive[gb] = 0;
			}
		}
	}
	int n = 0;
	for (int g = 0; g < ng && n < DEC_MAXG; g++) {
		if (!alive[g]) continue;
		dec_gate_t *G = &gates[n++]; G->mask = 0; real ss = 0; int k = 0;
		for (int j = 0; j < DEC_NC; j++) {
			int i = grp[g][j]; if (i < 0) continue;
			G->mask |= 1 << j;
			G->u[j] = (PK[j].x[i] + R(0.5)) * R(4.0);          /* geo.to_full: stride 2 / scale 0.5 */
			G->v[j] = ((PK[j].y[i] + R(0.5)) * R(2.0) - R(4.0)) * R(2.0);
			G->s[j] = PK[j].s[i]; ss += PK[j].s[i]; k++;
		}
		G->score = ss / (real)k;
	}
	return n;
}
