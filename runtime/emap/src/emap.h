/* emap: robot-centric elevation map for the VENTUNO Q (Adreno 623 OpenCL, A78C NEON), a port of the loco_hybrid
 * controller's MiniMap (studies/loco_hybrid/emap.py) plus the foothold maps of its planner (dial_go1._maps).
 * Per update (one depth frame):
 *   1. scroll: the grid centre follows the base in whole cells (d = rint((base_xy - c) / res)); heights roll with the
 *      grid (as torch.roll), variance of the cells that enter is reset to init_var
 *   2. points: every depth pixel in (min_range, max_range) is back-projected (pinhole, fovy, z-depth), moved to the
 *      world frame with the camera pose and binned to its cell; per cell: max height and min measurement variance
 *      (sensor_noise * range^2)^2 + 1e-6 over the frame's points
 *   3. fuse: hit cells: K = V / (V + v_meas), h += K (z_max - h), V = (1 - K) V; every cell: V += time_var
 *   4. fill: valid = V < 0.5; an invalid cell takes the nearest valid cell within fill_r cells (offset order (d^2, dy,
 *      dx)), else the caller's fallback height
 *   5. maps: fmax = max filter of the filled map over k_fill = max(rint(0.20 / res) | 1, 3) cells; cost = max(edge,
 *      2 hole) with edge = (max - min over k_edge = max(rint(0.06 / res) | 1, 3)) > 0.04, hole = filled < fmax - 0.15
 * Options (emap_cfg.vis / fuse_mean / outlier, CPU backend only, off by default): visibility cleanup between 2 and 3
 * (ray marching against the scrolled old map), mean fusion and outlier rejection in 3.
 * Grid index [iy][ix], world-yaw aligned, cell (ix, iy) centre = c + ((ix, iy) - (n - 1) / 2) * res.
 * Backends: EMAP_CPU (NEON + OpenMP threads), EMAP_GPU (OpenCL; completion by a host-polled flag). */
#ifndef EMAP_H
#define EMAP_H
#ifdef __cplusplus
extern "C" {
#endif

enum { EMAP_CPU = 0, EMAP_GPU = 1 };

typedef struct {
    int backend;            /* EMAP_CPU | EMAP_GPU */
    int n;                  /* grid side (cells) */
    double res;             /* cell size (m; double as the reference: centre math in double, binning in float) */
    int W, H;               /* depth image */
    float fovy_deg;
    float min_range, max_range;              /* default 0.05, 3.0 (z-depth, m) */
    float sensor_noise, time_var, init_var;  /* default 0.05, 1e-4, 10 */
    int fill_r;             /* default 6 cells */
    int threads;            /* CPU backend: OpenMP threads (default 1) */
    int gpu_in_map;         /* GPU: 1 = depth in a persistently mapped host buffer (zero copy), 0 = write buffer */
    /* options (CPU backend; all off by default = the MiniMap port above; MiniMap(vis=, fuse=, outlier=) in emap.py) */
    int vis;                /* 1: visibility cleanup (EMC style) before fusion, against the scrolled old map: rays from the
                               camera to every vis_stride-th valid pixel (row-major order) are marched in steps vis_step from
                               s = vis_step while s < min(|ray| - vis_skip, vis_max_len); a sample in a cell that is valid
                               (var < 0.5), not hit by this frame, with h > z_ray + vis_margin is a penetration (once per run
                               of consecutive samples in a cell); each penetration adds vis_var to the cell's variance */
    int vis_stride;         /* default 4 */
    float vis_step, vis_max_len, vis_skip, vis_margin, vis_var;   /* default res / sqrt 2, 2.5, 0.10, 0.03, 0.1 */
    int fuse_mean;          /* 1: per-cell mean of the frame's points instead of the max (fuse_k > 0: min(max, mean + k std)) */
    float fuse_k;
    float outlier, outlier_var;   /* outlier > 0: a valid hit cell with |z - h| > outlier * sqrt(var + v_meas) is not fused,
                                     its variance grows by outlier_var (default 0.1) */
} emap_cfg;

typedef struct {
    float base[3];          /* base position (world): the grid follows base[0..1] */
    float cam_t[3];         /* camera position (world) */
    float cam_R[9];         /* camera -> world rotation, row-major; camera frame x right, y up, -z forward */
    float fallback;         /* height for cells with no valid cell within fill_r */
} emap_pose;

typedef struct {
    const float *filled, *fmax, *cost;       /* n x n, valid until the next update */
    double cx, cy;          /* grid centre (world) */
    int npts;               /* points binned this update (CPU backend only; GPU: -1) */
    double t_ms[5];         /* CPU: points (+ visibility rays), fuse, fill, maps, total; GPU: enqueue, wait, -, -, total */
    double t_vis_ms;        /* CPU: of t_ms[0], the visibility-cleanup rays (0 when off) */
    int vis_rays, vis_pen;  /* rays marched / penetrations this update */
} emap_out;

typedef struct emap emap;
void emap_cfg_default(emap_cfg *c);
emap *emap_open(const emap_cfg *c);
float *emap_depth(emap *m);                 /* write the next depth frame here (W x H float, m) */
int emap_update(emap *m, const emap_pose *p, emap_out *o);
int emap_state(emap *m, float *h, float *var);   /* copy the fused height / variance grids (validation) */
void emap_prewarm(emap *m);                 /* GPU: enqueue + flush an empty kernel (wake the GPU before the next update); CPU: no-op */
void emap_close(emap *m);
double emap_now_ms(void);

#ifdef __cplusplus
}
#endif
#endif
