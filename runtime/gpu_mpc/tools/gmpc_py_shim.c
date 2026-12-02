/* gmpc_py_shim.c: flat C entry points for ctypes (scripts/closed_loop.py); host builds of the CPU backend. */
#include <stdlib.h>
#include <string.h>
#include "gmpc.h"

void *py_open(int model, int backend, int N, int H, int nd, int nsub, int threads)
{
    gmpc_cfg c;
    gmpc_default_cfg(&c, model);
    c.backend = backend; c.nsample = N; c.horizon = H; c.ndiffuse = nd; c.nsub = nsub; c.cpu_threads = threads;
    return gmpc_open(&c);
}
/* vq-integ: + Hnode and parameter overrides (np pairs idx, value in pv[2 i], pv[2 i + 1]; GP_* indices of gmpc_idx.h) */
void *py_open2(int model, int backend, int N, int H, int hn, int nd, int nsub, int threads, const float *pv, int np)
{
    gmpc_cfg c;
    gmpc_default_cfg(&c, model);
    c.backend = backend; c.nsample = N; c.horizon = H; c.hnode = hn; c.ndiffuse = nd; c.nsub = nsub; c.cpu_threads = threads;
    for (int i = 0; i < np; i++) c.params[(int)pv[2 * i]] = pv[2 * i + 1];
    return gmpc_open(&c);
}
void py_close(void *g) { gmpc_close(g); }
/* returns 0; nodes in/out ((hnode+1) x 12), u0 out (12), traj optional (H x 37), info out (rew_mean, rew_nominal, wall_ms) */
int py_plan(void *g, const float *state, const float *patch, float cx, float cy, float vx, float wz, float heading, float t0,
            unsigned seed, int nd, float *nodes, float *u0, float *traj, float *info)
{
    gmpc_input in;
    memset(&in, 0, sizeof in);
    in.state = state; in.patch = patch; in.cx = cx; in.cy = cy; in.vx = vx; in.wz = wz; in.heading = heading; in.t0 = t0;
    in.seed = seed; in.ndiffuse = nd;
    gmpc_output o;
    memset(&o, 0, sizeof o);
    o.nodes = nodes; o.u0 = u0; o.traj = traj;
    int r = gmpc_plan(g, &in, &o);
    info[0] = o.rew_mean; info[1] = o.rew_nominal; info[2] = (float)o.t_wall_ms;
    return r;
}
void py_shift(void *g, float *nodes, int k) { gmpc_shift(g, nodes, k); }
/* vq-integ: the joint targets of a plan's first control (FULL model: actions in [-1, 1] mapped to the joint ranges, as
 * the CPU backend's u0), for plans held over several ticks */
#include "gmpc_idx.h"
#include "gmpc_int.h"
void py_u0(void *g_, const float *nodes, float *u0)
{
    const struct gmpc *g = g_;
    float u[(GMPC_MAXH + 1) * 12];
    gmpc_nodes_to_u(g_, nodes, u);
    for (int i = 0; i < 12; i++) {
        float a = u[i] < -1 ? -1 : (u[i] > 1 ? 1 : u[i]);
        int k = i % 3;
        u0[i] = g->P[GP_JLO0 + 2 * k] + (a + 1) * 0.5f * (g->P[GP_JHI0 + 2 * k] - g->P[GP_JLO0 + 2 * k]);
    }
}
