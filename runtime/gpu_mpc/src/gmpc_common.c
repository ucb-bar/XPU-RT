/* gmpc_common.c: configuration defaults, DIAL's quadratic node splines (FITPACK interpolation, k = 2, as scipy /
 * jax_cosmo InterpolatedUnivariateSpline), noise schedule, shift, the softmax update and backend dispatch. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "gmpc_int.h"
#define PRM(i) (P[i])
#define CONST static const
#define CP const
#define PT float
#include "go1_params.h"
#undef CONST
#undef CP
#undef PT
#include "gmpc_idx.h"

double gmpc_now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }

void gmpc_default_cfg(gmpc_cfg *c, int model)
{
    memset(c, 0, sizeof *c);
    c->model = model; c->backend = GMPC_GPU;
    c->nsample = 1024; c->horizon = 16; c->hnode = 4; c->ndiffuse = 2; c->nsub = model == GMPC_FULL ? 2 : 1;
    c->dt = 0.02f; c->temp = 0.05f; c->horizon_diffuse_factor = 0.9f; c->traj_diffuse_factor = 0.5f;
    c->sigma_scale = model == GMPC_FULL ? 1.0f : 25.0f;
    c->map_n = 61; c->map_res = 0.04f; c->cpu_threads = 4; c->wait_mode = 3;
    float *P = c->params;
    /* contact (fit against CPU MuJoCo, scripts/validate_fo.py; REPORT.md) */
    P[GP_KN] = 0; P[GP_BN] = 0; P[GP_MU] = 0.6f; P[GP_VEPS] = 0; P[GP_MEFF] = 0;     /* KN = 0: by substeps (gmpc_common_init) */
    /* dial_go1 cost */
    P[GP_GFREQ] = 2.0f; P[GP_DUTY] = 0.45f; P[GP_AMP] = 0.08f; P[GP_HBODY] = 0.28f;
    P[GP_WGAIT] = 0.1f; P[GP_WUP] = 0.5f; P[GP_WYAW] = 0.3f; P[GP_WVEL] = 1.0f; P[GP_WW] = 1.0f; P[GP_WH] = 25.0f; P[GP_WFH] = 0.5f;
    P[GP_JLO0] = -0.5f; P[GP_JHI0] = 0.5f; P[GP_JLO1] = 0.2f; P[GP_JHI1] = 1.6f; P[GP_JLO2] = -2.6f; P[GP_JHI2] = -1.0f;
    P[GP_IMPKD] = 1; P[GP_JLIM] = 1; P[GP_WCLR] = 400;
    P[GP_PH0] = 0; P[GP_PH1] = 0.5f; P[GP_PH2] = 0.5f; P[GP_PH3] = 0;
    P[GP_UPD] = 0;
    /* SRBD: Go1 mass, composite inertia at the home pose (CRBA about the CoM, trunk frame; scripts/srbd_inertia.py) */
    P[GP_SMASS] = (float)G_MASS_TOTAL;
    P[GP_SI0] = 0.12337f; P[GP_SI1] = 0.39646f; P[GP_SI2] = 0.41698f; P[GP_SI3] = -0.000438f; P[GP_SI4] = -0.015343f; P[GP_SI5] = -0.000103f;
    P[GP_SFZMAX] = 150; P[GP_SQZ] = 50; P[GP_SQV] = 2; P[GP_SQVZ] = 1; P[GP_SQRP] = 20; P[GP_SQYAW] = 2; P[GP_SQW] = 0.2f;
    P[GP_SQWZ] = 1; P[GP_SRF] = 1e-5f;
}

/* ---- FITPACK interpolating spline of degree 2 (fpcurf with s = 0: interior knots at the midpoints x(j-1), x(j),
 * j = 3 .. m-1, 1-based), as a matrix: out (ne x m) maps data values at xs to the spline at xe. */
static void bsp2(const double *t, int nt, double x, double *N)   /* the nt-3 basis values at x */
{
    int nb = nt - 3;
    double b[64];
    int last = nt - 4;                 /* last non-empty interval index for x = right end */
    for (int i = 0; i < nt - 1; i++) b[i] = (t[i] <= x && x < t[i + 1]) ? 1 : 0;
    if (x >= t[nt - 1]) { for (int i = 0; i < nt - 1; i++) b[i] = 0; b[last] = 1; }
    for (int k = 1; k <= 2; k++)
        for (int i = 0; i < nt - 1 - k; i++) {
            double a = 0, c = 0;
            if (t[i + k] > t[i]) a = (x - t[i]) / (t[i + k] - t[i]) * b[i];
            if (t[i + k + 1] > t[i + 1]) c = (t[i + k + 1] - x) / (t[i + k + 1] - t[i + 1]) * b[i + 1];
            b[i] = a + c;
        }
    for (int i = 0; i < nb; i++) N[i] = b[i];
}
static int spline2_matrix(const double *xs, int m, const double *xe, int ne, double *out)
{
    double t[80];
    int nt = 0;
    for (int i = 0; i < 3; i++) t[nt++] = xs[0];
    for (int j = 2; j <= m - 2; j++) t[nt++] = 0.5 * (xs[j - 1] + xs[j]);      /* 0-based midpoints (1,2) .. (m-3, m-2) */
    for (int i = 0; i < 3; i++) t[nt++] = xs[m - 1];
    if (nt - 3 != m) { fprintf(stderr, "gmpc: spline knots %d for %d points\n", nt, m); return -1; }
    double M[66 * 66], Inv[66 * 66];
    for (int j = 0; j < m; j++) bsp2(t, nt, xs[j], M + j * m);
    for (int i = 0; i < m * m; i++) Inv[i] = (i / m == i % m);
    for (int c = 0; c < m; c++) {          /* Gauss-Jordan with partial pivoting */
        int p = c;
        for (int r = c + 1; r < m; r++) if (fabs(M[r * m + c]) > fabs(M[p * m + c])) p = r;
        for (int k = 0; k < m; k++) { double x = M[c * m + k]; M[c * m + k] = M[p * m + k]; M[p * m + k] = x; x = Inv[c * m + k]; Inv[c * m + k] = Inv[p * m + k]; Inv[p * m + k] = x; }
        double d = 1 / M[c * m + c];
        for (int k = 0; k < m; k++) { M[c * m + k] *= d; Inv[c * m + k] *= d; }
        for (int r = 0; r < m; r++) if (r != c) {
            double f = M[r * m + c];
            for (int k = 0; k < m; k++) { M[r * m + k] -= f * M[c * m + k]; Inv[r * m + k] -= f * Inv[c * m + k]; }
        }
    }
    double N[66];
    for (int e = 0; e < ne; e++) {
        bsp2(t, nt, xe[e], N);
        for (int j = 0; j < m; j++) { double s = 0; for (int i = 0; i < m; i++) s += N[i] * Inv[i * m + j]; out[e * m + j] = s; }
    }
    return 0;
}

int gmpc_common_init(struct gmpc *g, const gmpc_cfg *c)
{
    g->c = *c;
    int H = c->horizon, HN = c->hnode;
    if (H < 2 || H > GMPC_MAXH || HN < 2 || HN > GMPC_MAXHN || c->ndiffuse < 1 || c->ndiffuse > GMPC_MAXND || c->nsample < 2) {
        fprintf(stderr, "gmpc: bad config H %d hnode %d ndiffuse %d nsample %d\n", H, HN, c->ndiffuse, c->nsample); return -1;
    }
    g->H = H; g->HN = HN; g->N = c->nsample;
    memcpy(g->P, c->params, sizeof g->P);
    float *P = g->P;
    P[GP_DT] = c->dt; P[GP_NSUB] = c->nsub; P[GP_H] = H; P[GP_HN] = HN; P[GP_N] = c->nsample; P[GP_TEMP] = c->temp;
    P[GP_MAPN] = c->map_n; P[GP_MAPRES] = c->map_res;
    if (P[GP_KN] <= 0) {     /* contact fitted against the controller's tangent-plane MuJoCo model (validate_fo.py, flat, sigma 0.3) */
        int ns = c->nsub;
        P[GP_KN] = ns <= 1 ? 2000 : (ns == 2 ? 8000 : (ns == 3 ? 16000 : 24000));
        P[GP_BN] = 0; P[GP_VEPS] = ns <= 2 ? 0.3f : 0.1f;
    }
    double tu[GMPC_MAXH + 1], tn[GMPC_MAXHN + 1];
    for (int i = 0; i <= H; i++) tu[i] = c->dt * H * i / H;
    for (int j = 0; j <= HN; j++) tn[j] = c->dt * H * j / HN;
    if (spline2_matrix(tn, HN + 1, tu, H + 1, g->B) || spline2_matrix(tu, H + 1, tn, HN + 1, g->A)) return -1;
    for (int k = 0; k < H; k++) for (int j = 0; j <= HN; j++) g->Bf[k * (HN + 1) + j] = (float)g->B[k * (HN + 1) + j];
    for (int i = 0; i < GMPC_MAXND; i++)
        for (int j = 0; j <= HN; j++)
            g->sig[i * (HN + 1) + j] = (float)(c->sigma_scale * pow(c->horizon_diffuse_factor, HN - j) * pow(c->traj_diffuse_factor, i));
    return 0;
}

void gmpc_nodes_to_u(const gmpc *g, const float *nodes, float *u)
{
    for (int k = 0; k <= g->H; k++)
        for (int i = 0; i < 12; i++) {
            double s = 0;
            for (int j = 0; j <= g->HN; j++) s += g->B[k * (g->HN + 1) + j] * nodes[j * 12 + i];
            u[k * 12 + i] = (float)s;
        }
}

void gmpc_shift(const gmpc *g, float *nodes, int k)
{
    float u[(GMPC_MAXH + 1) * 12];
    int H = g->H;
    gmpc_nodes_to_u(g, nodes, u);
    for (int t = 0; t <= H; t++)
        for (int i = 0; i < 12; i++) {
            float fill = 0;
            if (g->c.model == GMPC_SRBD && i % 3 == 2) fill = g->P[GP_SMASS] * 9.81f / 4;
            u[t * 12 + i] = t + k <= H ? u[(t + k) * 12 + i] : fill;
        }
    for (int j = 0; j <= g->HN; j++)
        for (int i = 0; i < 12; i++) {
            double s = 0;
            for (int t = 0; t <= H; t++) s += g->A[j * (H + 1) + t] * u[t * 12 + i];
            nodes[j * 12 + i] = (float)s;
        }
}

void gmpc_update(const struct gmpc *g, const float *rew, const float *Ys, float *nodes, float *rmean)
{
    int N1 = g->N + 1, K = (g->HN + 1) * 12;
    double m = 0, v = 0, rmax = -1e300;
    for (int n = 0; n < N1; n++) { m += rew[n]; if (rew[n] > rmax) rmax = rew[n]; }
    m /= N1;
    for (int n = 0; n < N1; n++) v += (rew[n] - m) * (rew[n] - m);
    double sd = sqrt(v / N1), T = g->c.temp, base, sc;
    if (g->P[GP_UPD] == 0) { base = rew[N1 - 1]; sc = 1 / ((sd + 1e-6) * T); }
    else { base = rmax; sc = 1 / T; }
    double lmax = (rmax - base) * sc, S = 0, acc[(GMPC_MAXHN + 1) * 12] = {0};
    for (int n = 0; n < N1; n++) {
        double w = exp((rew[n] - base) * sc - lmax);
        S += w;
        for (int i = 0; i < K; i++) acc[i] += w * Ys[(size_t)n * K + i];
    }
    for (int i = 0; i < K; i++) nodes[i] = (float)(acc[i] / S);
    if (rmean) *rmean = (float)m;
}

#ifdef GMPC_NO_GPU     /* CPU-only builds */
gmpc *gmpc_gpu_open(const gmpc_cfg *c) { (void)c; fprintf(stderr, "gmpc: no GPU backend in this build\n"); return NULL; }
int gmpc_gpu_probe(const gmpc_cfg *c) { (void)c; return -1; }
gmpc *gmpc_split_open(const gmpc_cfg *c) { (void)c; fprintf(stderr, "gmpc: no GPU backend in this build\n"); return NULL; }
void gmpc_split_prewake(struct gmpc *g) { (void)g; }
void gmpc_split_set_par(gmpc *g, gmpc_par_fn par, void *pctx) { (void)g; (void)par; (void)pctx; }
int gmpc_split_ng(const gmpc *g) { (void)g; return 0; }
#endif
gmpc *gmpc_open(const gmpc_cfg *c)
{
    return c->backend == GMPC_CPU ? gmpc_cpu_open(c) : (c->backend == GMPC_SPLIT ? gmpc_split_open(c) : gmpc_gpu_open(c));
}
void gmpc_close(gmpc *g) { if (g) g->close(g); }
void gmpc_split_prewake(struct gmpc *g);
void gmpc_prewake(gmpc *g)
{
    if (g->c.backend == GMPC_CPU) gmpc_cpu_split_wake(g);
    else if (g->c.backend == GMPC_SPLIT) gmpc_split_prewake(g);
}
int gmpc_plan(gmpc *g, const gmpc_input *in, gmpc_output *out) { return g->plan(g, in, out); }
int gmpc_set_param(gmpc *g, int idx, float v)
{
    static const int D[] = GP_DYN_LIST, DG[] = GP_GAIT_DYN_LIST;
    if (idx < 0 || idx >= GMPC_NP) return -1;
    int dyn = 0;
    for (unsigned k = 0; k < sizeof D / sizeof D[0]; k++) dyn |= D[k] == idx;
    if (g->P[GP_GAITDYN] > 0) for (unsigned k = 0; k < sizeof DG / sizeof DG[0]; k++) dyn |= DG[k] == idx;
    if (g->c.backend != GMPC_CPU && !dyn) return -1;      /* GPU and split: compiled-in */
    g->P[idx] = v; g->c.params[idx] = v;
    return 0;
}
int gmpc_last_samples(gmpc *g, float *rew, float *Ys) { return g->last ? g->last(g, rew, Ys) : -1; }
const gmpc_cfg *gmpc_get_cfg(const gmpc *g) { return &g->c; }

/* FLOPs per sample-tick as issued on the GPU, from the generated straight-line blocks (tools/gen/trace.cc counts, one
 * operation = one add / mul / div / sqrt / compare / select; an FMA counts 2): FULL per lane and substep phase 1 (1488) +
 * phase 2 (590), per lane and tick the reward (321 + 25 hip) and the node spline + targets (6 K + 18); the trunk solve and the
 * base terms run on all 4 lanes (counted 4x). SRBD: tick (470) + spline (24 K). Map preprocessing and the update excluded. */
double gmpc_tick_flops(const gmpc_cfg *c)
{
    int K = c->hnode + 1;
    if (c->model == GMPC_SRBD) return 470.0 + 24.0 * K;
    return 4.0 * (2078.0 * c->nsub + 346.0 + 6.0 * K + 18.0);
}
