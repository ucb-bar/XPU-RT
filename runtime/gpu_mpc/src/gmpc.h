/* gmpc.h: sampling-MPC rollout engine (DIAL-MPC annealed MPPI) for the Go1, on the Adreno 623 (OpenCL) or on the CPU
 * (4-lane NEON, pthreads). Two models (gmpc_model.h): GMPC_SRBD (single rigid body, foot forces, given contact schedule;
 * Quadruped-PyMPC style) and GMPC_FULL (floating base + 12 joints, ABA, PD actuators, feet-only penalty contacts on a
 * heightmap patch; DIAL-MPC / MJX style, loco-hybrid dial_go1 cost).
 *
 * One plan = Ndiffuse annealing iterations; each samples Nsample node sequences around the current nodes (node 0 fixed),
 * rolls them out over H ticks (plus the unperturbed mean as sample Nsample), and replaces the nodes by the softmax-weighted
 * mean. Blocking call; one handle per thread. Link: gmpc_rt.c gmpc_common.c (-lOpenCL) and/or gmpc_cpu.c gmpc_common.c
 * (-lpthread), -lm. */
#ifndef GMPC_H
#define GMPC_H
#ifdef __cplusplus
extern "C" {
#endif

enum { GMPC_SRBD = 0, GMPC_FULL = 1 };
enum { GMPC_GPU = 0, GMPC_CPU = 1, GMPC_SPLIT = 2 };     /* GMPC_SPLIT (idle-opt): CPU team + GPU per iteration, gmpc_split.c */
#define GMPC_NP 72          /* parameter vector length (indices GP_* in gmpc_idx.h) */
#define GMPC_NU 12
#define GMPC_MAXHN 8
#define GMPC_MAXND 16
#define GMPC_MAXH 64

typedef struct {
    int model;              /* GMPC_SRBD / GMPC_FULL */
    int backend;            /* GMPC_GPU / GMPC_CPU */
    int nsample;            /* samples per iteration (the mean is evaluated in addition) */
    int horizon;            /* H ticks of dt */
    int hnode;              /* spline nodes - 1 (DIAL Hnode) */
    int ndiffuse;           /* annealing iterations per plan */
    int nsub;               /* physics substeps per tick (FULL) */
    float dt;               /* tick (s) */
    float temp;             /* softmax temperature (DIAL temp_sample) */
    float horizon_diffuse_factor, traj_diffuse_factor, sigma_scale;   /* noise schedule (DIAL) */
    int map_n;              /* heightmap patch n x n */
    float map_res;
    int cpu_threads;        /* CPU backend */
    int wait_mode;          /* GPU completion: 0 clFinish, 1 flush + spin on the last event, 3 poll a flag in host memory */
    float params[GMPC_NP];  /* the rest of the parameter vector (contact, cost weights, joint ranges, SRBD); see
                               gmpc_default_cfg; the fields above override their GP_* entries */
} gmpc_cfg;

typedef struct {
    const float *state;     /* FULL: qpos (19) | qvel (18), MuJoCo order (free joint: p, quat wxyz, v world, w body);
                               SRBD: p (3) quat (4) v world (3) w body (3) */
    const float *patch;     /* FULL: map_n x map_n heights [iy][ix], world-yaw aligned, centred at (cx, cy) */
    float cx, cy;
    float vx, vy, wz, heading;      /* command (vy: SRBD only; FULL follows dial_go1: vy target 0) */
    float t0;               /* gait clock at the state (s) */
    float zref;             /* SRBD: trunk height target */
    const float *contact;   /* SRBD: H x 4 contact flags (FR FL RR RL) */
    const float *feet;      /* SRBD: H x 12 world foot positions */
    unsigned seed;
    int ndiffuse;           /* 0: cfg->ndiffuse; else this plan's iterations (<= GMPC_MAXND; dial_go1 runs 8 at start) */
} gmpc_input;

typedef struct {
    float *nodes;           /* in: previous plan (shift it first: gmpc_shift); out: the new plan, (hnode+1) x 12 */
    float *u0;              /* out (12): first control: FULL joint targets (rad), SRBD foot forces (N, world) */
    float *traj;            /* out (optional): H x state of the mean sample in the last iteration (FULL 37, SRBD 13) */
    float rew_mean;         /* out: mean reward of the samples in the last iteration */
    float rew_nominal;      /* out: reward of the mean (unperturbed) sample in the last iteration */
    double t_wall_ms;       /* out: wall time of gmpc_plan */
    double t_dev_ms;        /* out: GPU: first kernel start -> last kernel end (event profiling), CPU: = wall */
    double t_enq_ms;        /* out: GPU: host time to enqueue the plan (writes + launches + reads), before the wait */
    double t_pre_ms;        /* out: GPU: first enqueue -> first kernel start (device clock aligned at the first write) */
    double t_tail_ms;       /* out: GPU: last kernel end -> gmpc_plan returns */
} gmpc_output;

typedef struct gmpc gmpc;

void gmpc_default_cfg(gmpc_cfg *c, int model);
gmpc *gmpc_open(const gmpc_cfg *c);        /* NULL on failure (message on stderr) */
void gmpc_close(gmpc *g);
int gmpc_plan(gmpc *g, const gmpc_input *in, gmpc_output *out);
/* DIAL shift by k ticks: nodes -> controls (spline), roll by k, fill the tail (FULL: action 0 as dial_go1.shift, SRBD:
 * mg/4 vertical per foot), back to nodes */
void gmpc_shift(const gmpc *g, float *nodes, int k);
/* controls u (H+1 x 12) of nodes (hnode+1 x 12) */
void gmpc_nodes_to_u(const gmpc *g, const float *nodes, float *u);
/* change one parameter between plans; on the GPU only the per-plan (GP_DYN_LIST) indices take effect without a reopen;
 * returns 0, or -1 for a compiled-in index on the GPU backend */
int gmpc_set_param(gmpc *g, int idx, float v);
const gmpc_cfg *gmpc_get_cfg(const gmpc *g);
/* nominal FLOPs of one rollout tick per sample (counted on the scalar model, see tools/flopcount) */
double gmpc_tick_flops(const gmpc_cfg *c);

/* debug / validation: rewards (N+1) and sampled nodes ((N+1) x (hnode+1) x 12) of the last iteration of the last plan */
int gmpc_last_samples(gmpc *g, float *rew, float *Ys);

/* backends (gmpc_open dispatches on cfg->backend) */
gmpc *gmpc_gpu_open(const gmpc_cfg *c);
gmpc *gmpc_cpu_open(const gmpc_cfg *c);
gmpc *gmpc_split_open(const gmpc_cfg *c);
/* idle-opt: wake a sleeping CPU team ahead of a known release (CPU backend with GMPC_CPU_SPIN_US >= 0, split backend);
 * the workers spin for their budget again. No-op for the GPU backend. */
void gmpc_prewake(gmpc *g);
int gmpc_gpu_probe(const gmpc_cfg *c);
/* vq-integ: CPU backend with an external fork-join (e.g. the XPU-RT walker's team): par(pctx, n, body, arg) must call
 * body(arg, i0, i1) over a partition of [0, n) and return when all parts are done. NULL restores the own workers. */
typedef void (*gmpc_par_fn)(void *pctx, int n, void (*body)(void *arg, int i0, int i1), void *arg);
void gmpc_cpu_set_par(gmpc *g, gmpc_par_fn par, void *pctx);     /* split backend: its CPU half (vq-integ2) */
int gmpc_split_ng(const gmpc *g);      /* vq-integ2: split backend: the GPU's samples per iteration (fixed or the current adaptive) */     /* debug: per-kernel private size / limits / time (gmpc_rt.c) */

#ifdef __cplusplus
}
#endif
#endif
