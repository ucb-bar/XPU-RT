/* emap: configuration, dispatch, grid scroll, fill offsets, ray tables */
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "emap_int.h"

double emap_now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

void emap_cfg_default(emap_cfg *c)
{
    memset(c, 0, sizeof *c);
    c->n = 61; c->res = 0.04; c->W = 106; c->H = 60; c->fovy_deg = 58.0f;
    c->min_range = 0.05f; c->max_range = 3.0f;
    c->sensor_noise = 0.05f; c->time_var = 1e-4f; c->init_var = 10.0f;
    c->fill_r = 6; c->threads = 1;
    c->vis = 0; c->vis_stride = 4; c->vis_step = 0.0f; c->vis_max_len = 2.5f; c->vis_skip = 0.10f; c->vis_margin = 0.03f;
    c->vis_var = 0.1f; c->fuse_mean = 0; c->fuse_k = 0.0f; c->outlier = 0.0f; c->outlier_var = 0.1f;
}

static int odd_k(double w, double res)
{
    int k = (int)nearbyint(w / res) | 1;       /* python round (half even) on the same doubles */
    return k < 3 ? 3 : k;
}

static int cmp_off(const void *a, const void *b)
{
    const int *x = a, *y = b;
    if (x[0] != y[0]) return x[0] - y[0];
    if (x[1] != y[1]) return x[1] - y[1];
    return x[2] - y[2];
}

int emap_common_init(emap *m, const emap_cfg *c)
{
    m->c = *c;
    m->cx = m->cy = 0.0;
    m->kf = odd_k(0.20, c->res);
    m->ke = odd_k(0.06, c->res);
    int r = c->fill_r, cap = (2 * r + 1) * (2 * r + 1), k = 0;
    int *t = malloc(sizeof(int) * 3 * (size_t)(cap + 1));
    for (int dy = -r; dy <= r; dy++)
        for (int dx = -r; dx <= r; dx++) {
            int d2 = dy * dy + dx * dx;
            if (d2 > 0 && d2 <= r * r) { t[3 * k] = d2; t[3 * k + 1] = dy; t[3 * k + 2] = dx; k++; }
        }
    qsort(t, (size_t)k, sizeof(int) * 3, cmp_off);
    m->noff = k;
    m->off = malloc(sizeof(short) * 2 * (size_t)(k + 1));
    for (int i = 0; i < k; i++) { m->off[2 * i] = (short)t[3 * i + 1]; m->off[2 * i + 1] = (short)t[3 * i + 2]; }
    free(t);
    /* emap.depth_to_points: f = (H / 2) / tan(fovy / 2); x = (u - (W - 1) / 2) / f * dz (float64, then float32) */
    double f = (c->H / 2.0) / tan(c->fovy_deg * M_PI / 360.0);
    m->xr = malloc(sizeof(float) * (size_t)c->W);
    m->yr = malloc(sizeof(float) * (size_t)c->H);
    for (int u = 0; u < c->W; u++) m->xr[u] = (float)((u - (c->W - 1) / 2.0) / f);
    for (int v = 0; v < c->H; v++) m->yr[v] = (float)(-(v - (c->H - 1) / 2.0) / f);
    return 0;
}

void emap_common_free(emap *m)
{
    free(m->off); free(m->xr); free(m->yr);
}

/* MiniMap._shift: d = round((base_xy - c) / res); c += d * res */
void emap_scroll(emap *m, const emap_pose *p, int *dx, int *dy)
{
    *dx = (int)nearbyint(((double)p->base[0] - m->cx) / m->c.res);
    *dy = (int)nearbyint(((double)p->base[1] - m->cy) / m->c.res);
    m->cx += *dx * m->c.res;
    m->cy += *dy * m->c.res;
}

emap *emap_open(const emap_cfg *c)
{
    if (c->backend == EMAP_GPU) {
        if (c->vis || c->fuse_mean || c->outlier > 0) { fprintf(stderr, "emap: vis / fuse_mean / outlier are CPU-backend options\n"); return NULL; }
#ifdef EMAP_NO_GPU
        fprintf(stderr, "emap: built without the GPU backend\n");
        return NULL;
#else
        return emap_gpu_open(c);
#endif
    }
    return emap_cpu_open(c);
}
float *emap_depth(emap *m) { return m->depth(m); }
int emap_update(emap *m, const emap_pose *p, emap_out *o) { return m->update(m, p, o); }
int emap_state(emap *m, float *h, float *v) { return m->state(m, h, v); }
void emap_close(emap *m) { if (m) m->close(m); }
void emap_prewarm(emap *m) { if (m->prewarm) m->prewarm(m); }
