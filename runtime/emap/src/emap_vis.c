/* emap visibility cleanup (emap_cfg.vis): rays of one image row, marched against the scrolled old map. Built with
 * -ffp-contract=off so that every multiply and add rounds separately, as the torch reference (emap.py MiniMap) does. */
#include <math.h>
#include "emap_int.h"

int emap_vis_row(const emap *m, const float *P, const float *dep, int v, int g, int dx, int dy, const float *ho,
                 const float *vo, const unsigned char *hitm, int *pen, int *npen)
{
    const emap_cfg *c = &m->c;
    const int W = c->W, n = c->n, stride = c->vis_stride < 1 ? 1 : c->vis_stride;
    const double stepd = c->vis_step > 0 ? (double)c->vis_step : c->res / sqrt(2.0);
    const float stepf = (float)stepd, resf = (float)c->res, half = (float)((n - 1) / 2.0), c0 = (float)m->cx, c1 = (float)m->cy;
    const float lo = c->min_range, hi = c->max_range, yv = m->yr[v], iv = c->init_var;
    const float skip = c->vis_skip, maxlen = c->vis_max_len, margin = c->vis_margin;
    const int K = (int)ceil((double)c->vis_max_len / stepd) + 1;
    int rays = 0, np = 0;
    for (int u = 0; u < W; u++) {
        const float dz = dep[u];
        if (!(dz > lo && dz < hi)) continue;
        const int sel = g % stride == 0;
        g++;
        if (!sel) continue;
        rays++;
        const float x = m->xr[u] * dz, y = yv * dz, z = -dz;
        const float wx = x * P[0] + y * P[1] + z * P[2] + P[9];
        const float wy = x * P[3] + y * P[4] + z * P[5] + P[10];
        const float wz = x * P[6] + y * P[7] + z * P[8] + P[11];
        const float ex = wx - P[9], ey = wy - P[10], ez = wz - P[11];
        const float L = sqrtf(ex * ex + ey * ey + ez * ez), Lc = L > 1e-9f ? L : 1e-9f;
        const float ux = ex / Lc, uy = ey / Lc, uz = ez / Lc;
        const float a = L - skip, send = a < maxlen ? a : maxlen;
        int last = -2;
        for (int k = 1; k <= K; k++) {
            const float s = (float)k * stepf;
            if (!(s < send)) break;
            const float px = P[9] + ux * s, py = P[10] + uy * s, pz = P[11] + uz * s;
            const int ix = (int)nearbyintf((px - c0) / resf + half), iy = (int)nearbyintf((py - c1) / resf + half);
            if (ix < 0 || ix >= n || iy < 0 || iy >= n) { last = -1; continue; }
            const int l = iy * n + ix;
            if (l == last) continue;
            last = l;
            if (hitm[l]) continue;
            const int sy = iy + dy, sx = ix + dx, src = (((sy % n) + n) % n) * n + ((sx % n) + n) % n;
            const float var = (sy >= 0 && sy < n && sx >= 0 && sx < n) ? vo[src] : iv;
            if (!(var < 0.5f)) continue;
            if (ho[src] > pz + margin) { __atomic_fetch_add(pen + l, 1, __ATOMIC_RELAXED); np++; }
        }
    }
    *npen += np;
    return rays;
}
