/* gmpc_py_shim2.c (loco-hybrid copy): ctypes entry points with the full config (Hnode, map, substeps, cost params). */
#include <stdlib.h>
#include <string.h>
#include "gmpc.h"
#include "gmpc_idx.h"
#define GP_COSTV1 63
/* f: [dt, temp, hdf, tdf, sigma_scale, map_res, gait_amp, h_body, costv1, jlim, jlo0, jhi0, jlo1, jhi1, jlo2, jhi2] */
void *py_open2(int N, int H, int hnode, int nd, int nsub, int map_n, int threads, const float *f)
{
    gmpc_cfg c;
    gmpc_default_cfg(&c, GMPC_FULL);
    c.backend = GMPC_CPU; c.nsample = N; c.horizon = H; c.hnode = hnode; c.ndiffuse = nd; c.nsub = nsub; c.cpu_threads = threads;
    c.dt = f[0]; c.temp = f[1]; c.horizon_diffuse_factor = f[2]; c.traj_diffuse_factor = f[3]; c.sigma_scale = f[4];
    c.map_n = map_n; c.map_res = f[5];
    c.params[GP_AMP] = f[6]; c.params[GP_HBODY] = f[7]; c.params[GP_COSTV1] = f[8]; c.params[GP_JLIM] = f[9];
    c.params[GP_JLO0] = f[10]; c.params[GP_JHI0] = f[11]; c.params[GP_JLO1] = f[12]; c.params[GP_JHI1] = f[13]; c.params[GP_JLO2] = f[14]; c.params[GP_JHI2] = f[15];
    return gmpc_open(&c);
}
void py_close(void *g) { gmpc_close(g); }
int py_plan(void *g, const float *state, const float *patch, float cx, float cy, float vx, float wz, float heading, float t0,
            unsigned seed, int nd, float *nodes, float *u0, float *info)
{
    gmpc_input in; memset(&in, 0, sizeof in);
    in.state = state; in.patch = patch; in.cx = cx; in.cy = cy; in.vx = vx; in.wz = wz; in.heading = heading; in.t0 = t0;
    in.seed = seed; in.ndiffuse = nd;
    gmpc_output o; memset(&o, 0, sizeof o);
    o.nodes = nodes; o.u0 = u0;
    int r = gmpc_plan(g, &in, &o);
    info[0] = o.rew_mean; info[1] = o.rew_nominal; info[2] = (float)o.t_wall_ms;
    return r;
}
void py_shift(void *g, float *nodes, int k) { gmpc_shift(g, nodes, k); }
