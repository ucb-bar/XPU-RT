/* gmpc_eff.c: see gmpc_eff.h */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "gmpc_eff.h"
#include "gmpc_idx.h"

static float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
static int gmpc_eff_preset1(gmpc_eff *e, const char *name);
static int cmpf(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }

int gmpc_eff_preset(gmpc_eff *e, const char *name_in)
{
    char name[32];
    strncpy(name, name_in, sizeof name - 1); name[sizeof name - 1] = 0;
    size_t ln = strlen(name);
    int st = ln > 6 && !strcmp(name + ln - 6, "+stand");             /* "<preset>+stand": also the stand mode */
    if (st) name[ln - 6] = 0;
    int r = gmpc_eff_preset1(e, name);
    if (st) e->v_stand = 0.1f;
    return r;
}
static int gmpc_eff_preset1(gmpc_eff *e, const char *name)
{
    memset(e, 0, sizeof *e);
    e->d_f = 2.0f; e->d_duty = 0.45f; e->d_amp = 0.10f;
    if (!strcmp(name, "off")) return 0;
    if (!strcmp(name, "stand")) { e->v_stand = 0.1f; return 0; }
    if (!strcmp(name, "gated") || !strcmp(name, "ungated")) {
        e->sched = 1; e->f0 = 1.0f; e->fk = 1.0f; e->d0 = 0.65f; e->dk = 0.15f; e->a0 = 0.06f; e->ak = 0.04f; e->w_tau = 0.1f;
        if (!strcmp(name, "gated")) { e->gate_r0 = 0.08f; e->gate_r1 = 0.16f; }
        return 0;
    }
    return -1;
}

void gmpc_eff_cfg_open(const gmpc_eff *e, gmpc_cfg *c)
{
    if (e->sched || e->v_stand > 0) c->params[GP_GAITDYN] = 1;
    if (e->gate_r1 <= 0) { c->params[GP_WTAU] = e->w_tau; c->params[GP_WPOS] = e->w_pos; }   /* gated: set per plan */
}

float gmpc_eff_relief(const float *patch, int n, float res, float rad)
{
    float *v = malloc(sizeof(float) * n * n);
    int m = 0;
    for (int iy = 0; iy < n; iy++)
        for (int ix = 0; ix < n; ix++) {
            float x = (ix - 0.5f * (n - 1)) * res, y = (iy - 0.5f * (n - 1)) * res;
            if (x * x + y * y <= rad * rad) v[m++] = patch[iy * n + ix];
        }
    qsort(v, m, sizeof(float), cmpf);
    /* numpy percentile (linear interpolation) */
    float q[2], p[2] = {3, 97};
    for (int k = 0; k < 2; k++) {
        double r = p[k] / 100.0 * (m - 1); int lo = (int)floor(r); double f = r - lo;
        q[k] = (float)(v[lo] + (lo + 1 < m ? f * (v[lo + 1] - v[lo]) : 0));
    }
    free(v);
    return q[1] - q[0];
}

float gmpc_eff_apply(gmpc *g, const gmpc_eff *e, gmpc_eff_clock *clk, float vx, float wz, const float *patch, double t)
{
    const gmpc_cfg *c = gmpc_get_cfg(g);
    float v = fabsf(vx), gs = 1.0f;
    if (e->gate_r1 > 0) {
        float r = gmpc_eff_relief(patch, c->map_n, c->map_res, 0.7f);
        gs = clampf((e->gate_r1 - r) / fmaxf(e->gate_r1 - e->gate_r0, 1e-6f), 0, 1);
        gmpc_set_param(g, GP_WTAU, gs * e->w_tau);        /* CPU backend; ignored (-1) on the GPU */
        gmpc_set_param(g, GP_WPOS, gs * e->w_pos);
    }
    int stand = e->v_stand > 0 && v < e->v_stand && fabsf(wz) < 0.15f;
    float f = e->d_f, d = e->d_duty, a = e->d_amp;
    if (e->sched) {
        f = clampf(e->f0 + e->fk * v, 1.0f, 3.5f); d = clampf(e->d0 - e->dk * v, 0.3f, 0.85f); a = clampf(e->a0 + e->ak * v, 0.02f, 0.16f);
        f = e->d_f + gs * (f - e->d_f); d = e->d_duty + gs * (d - e->d_duty); a = e->d_amp + gs * (a - e->d_amp);
    }
    if (stand) d = 1.0f;
    if (e->sched || e->v_stand > 0) { gmpc_set_param(g, GP_GFREQ, f); gmpc_set_param(g, GP_DUTY, d); gmpc_set_param(g, GP_AMP, a); }
    if (!e->sched) return (float)t;
    if (!clk->init) { clk->phi = t * f; clk->init = 1; } else clk->phi += clk->f * (t - clk->t);
    clk->t = t; clk->f = f;
    return (float)(clk->phi / f);
}
