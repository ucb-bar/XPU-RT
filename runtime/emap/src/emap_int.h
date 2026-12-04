/* emap internals shared by the backends */
#ifndef EMAP_INT_H
#define EMAP_INT_H
#include "emap.h"

struct emap {
    emap_cfg c;
    double cx, cy;          /* grid centre (world), moved in whole cells as MiniMap._shift */
    int kf, ke;             /* max-filter / edge window sizes (odd) */
    int noff;               /* fill offsets, sorted by (d^2, dy, dx): off[2 k] = dy, off[2 k + 1] = dx */
    short *off;
    float *xr, *yr;         /* per column / row: (u - (W - 1) / 2) / f, -(v - (H - 1) / 2) / f */
    void *impl;
    int (*update)(emap *, const emap_pose *, emap_out *);
    int (*state)(emap *, float *, float *);
    float *(*depth)(emap *);
    void (*close)(emap *);
    void (*prewarm)(emap *);
};

int emap_common_init(emap *m, const emap_cfg *c);
void emap_common_free(emap *m);
void emap_scroll(emap *m, const emap_pose *p, int *dx, int *dy);
emap *emap_cpu_open(const emap_cfg *c);
emap *emap_gpu_open(const emap_cfg *c);
int emap_vis_row(const emap *m, const float *P, const float *dep, int v, int g, int dx, int dy, const float *ho,
                 const float *vo, const unsigned char *hitm, int *pen, int *npen);
#endif
