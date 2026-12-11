/* xw_exec_codegen.h -- codegen executor of the canonical walker: models compiled to per-dispatch C functions by
 * ModelBlaster's codegen (FireSim / Chipyard on Zephyr, K1 codegen on Linux).
 *
 * ModelBlaster's generated model API (pipeline/generate_skeleton.py) is, per model m and buffer set / backend BS:
 *     typedef void (*model_<m>_dispatch_fn)(model_<m>_state_t *);
 *     extern const model_<m>_dispatch_fn MODEL_<M>_DISPATCH_FNS_<BS>[MODEL_<M>_OP_COUNT];
 *     model_<m>_state_t { <inputs>; model_<m>_output_t *output; void *pool; int buf_set; }
 * and the kernels split their loops with modelblaster_pool_parallelize_1d(st->pool, fn, ctx, range, flags).
 * A unit of the walker table is one dispatch (one entry of the DISPATCH_FNS array); an entry's impl selects one of
 * the model's function tables (e.g. rvv / ime, cpu / gemmini). The team reaches the kernels as st->pool: link
 * xw_mbpool_shim.c instead of modelblaster_pool.c and a pool handle IS an xw_team (parallelize_1d forks over it).
 * A small per-model glue (generated next to the table, see tools/xw_table.py and DESIGN.md) sets the state's pool and
 * buffer set before a range runs. */
#ifndef XW_EXEC_CODEGEN_H
#define XW_EXEC_CODEGEN_H
#include "xw.h"

#define XW_CG_MAXIMPL 8   /* hw-suite K1 v4: 4 -> 8 (per-width rvv tables next to the mix tables) */
typedef void (*xw_cg_fn)(void *state);

typedef struct {
    const char *name;                   /* table model name; MODEL@K variants are separate entries */
    int n_units;                        /* MODEL_<M>_OP_COUNT (+1 when the table has zero-cost entries: a no-op unit) */
    int job_units;                      /* units of one job (job_end after unit job_units - 1); 0 = n_units */
    int n_impls;
    const xw_cg_fn *fns[XW_CG_MAXIMPL]; /* fns[impl][unit]: the DISPATCH_FNS table of each implementation */
    void *state;                        /* &model_<m>_state */
    size_t state_size;                  /* > 0: every dispatch runs on its own copy of the state (as the generated
                                           walkers do: concurrent dispatches of one model get their own pool and
                                           buf_set); 0: the shared state is passed */
    /* before a range: st->pool = pool (an xw_team, cast to modelblaster_pool_t), st->buf_set = inst % n_buf_sets */
    void (*bind)(void *state, void *pool, const xw_call *c);
    /* optional: called once per job before its first unit (input staging; FireSim: nothing) */
    void (*job_begin)(void *state, const xw_call *c);
    /* optional: called after the entry that runs unit job_units - 1 (a job whose last dispatch is its only output
     * writer); a job with several output heads on parallel branches uses entry_end and counts its units instead */
    void (*job_end)(void *state, const xw_call *c);
    /* optional: called after every entry of the model (e.g. count a job's completed units) */
    void (*entry_end)(void *state, const xw_call *c);
    uint32_t kinds;                     /* bit k: hart kind k may run it (0 = every non-accelerator kind) */
    int fence;                          /* 1: fence rw,rw around every dispatch (K1 static walker) */
} xw_cg_model;

typedef struct {
    int n;
    const xw_cg_model *m;
    /* IRQ guard (FireSim / Zephyr, the generated walker's XPURT_IRQ_GUARD): every dispatch function runs with
     * interrupts masked on its hart (xw_os_irq_lock), and so does every helper slice of a team entry (the pool shim).
     * A timer interrupt in the middle of a vector kernel can return with a scalar register corrupted (store fault at a
     * garbage address, seen on FireSim rvv yolov8_nano_sh). Set xw_config.team_spin_only with it: the master then
     * never blocks in the scheduler with interrupts masked. */
    int irq_guard;
} xw_codegen;

/* the guard flag the pool shim reads (set by xw_codegen_exec from cg->irq_guard) */
extern int xw_cg_irq_guard;

void xw_codegen_exec(xw_codegen *cg, xw_exec *ex);
#endif
