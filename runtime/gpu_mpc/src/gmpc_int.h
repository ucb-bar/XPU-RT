/* gmpc_int.h: state shared by the gmpc backends (internal) */
#ifndef GMPC_INT_H
#define GMPC_INT_H
#include "gmpc.h"
struct gmpc {
    gmpc_cfg c;
    float P[GMPC_NP];
    int H, HN, N;
    double B[(GMPC_MAXH + 1) * (GMPC_MAXHN + 1)];     /* nodes -> controls, (H+1) x (HN+1) */
    double A[(GMPC_MAXHN + 1) * (GMPC_MAXH + 1)];     /* controls -> nodes, (HN+1) x (H+1) */
    float Bf[GMPC_MAXH * (GMPC_MAXHN + 1)];           /* B rows 0..H-1, float (the rollouts use H ticks) */
    float sig[GMPC_MAXND * (GMPC_MAXHN + 1)];         /* per iteration, per node noise scale */
    int (*plan)(struct gmpc *, const gmpc_input *, gmpc_output *);
    void (*close)(struct gmpc *);
    int (*last)(struct gmpc *, float *rew, float *Ys);     /* debug: the last iteration's rewards (N+1) and nodes */
    void *impl;
};
int gmpc_common_init(struct gmpc *g, const gmpc_cfg *c);
/* softmax-weighted update shared by the CPU backend and the checks: rew (N+1), Ys (N+1) x (HN+1) x 12 -> nodes */
void gmpc_update(const struct gmpc *g, const float *rew, const float *Ys, float *nodes, float *rmean);
double gmpc_now_ms(void);
/* idle-opt split mode (gmpc_split.c): GPU part (gmpc_rt.c) and CPU-team part (gmpc_cpu.c) */
struct gmpc *gmpc_gpu_open2(const gmpc_cfg *c, int split);
int gmpc_gpu_split_begin(struct gmpc *g, const gmpc_input *in);
int gmpc_gpu_split_iter(struct gmpc *g, const float *Yb, unsigned seed, int it, int ng, void **ev);
int gmpc_gpu_split_wait(struct gmpc *g, int seqv, const float **rew, const float **Ys);
long gmpc_gpu_split_nslept(struct gmpc *g);
void gmpc_gpu_split_wspin(struct gmpc *g, double ms);
void gmpc_gpu_split_evtimes(void *ev, double *pre, double *dev);
void gmpc_cpu_split_wake(struct gmpc *g);
void gmpc_cpu_split_begin(struct gmpc *g, const gmpc_input *in);
void gmpc_cpu_split_run(struct gmpc *g, const float *Yb, int it, int g0, int g1, float *traj);
void gmpc_cpu_split_bufs(struct gmpc *g, float **rew, float **Ys);
int gmpc_cpu_split_wtimes(struct gmpc *g, double *last_ms);
#endif
