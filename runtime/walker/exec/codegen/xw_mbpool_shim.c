/* xw_mbpool_shim.c -- ModelBlaster's pool API (runtime/modelblaster_pool/modelblaster_pool.h) on walker teams.
 * Linked instead of modelblaster_pool.c in canonical-walker builds of codegen models: a pool handle is an xw_team
 * (the executor stores the entry's team in the model state's `pool`), parallelize_1d is one fork-join over it.
 * The walker owns every thread, so create / destroy / gangs are not used on this path (create returns NULL, which
 * the generated wrappers already treat as "run sequentially"). Declarations are local so the shim builds without
 * the ModelBlaster headers.
 *
 * Also the pool's run checks the generated models and walkers use (A28, FireSim): late weight repacks inside the run
 * window (a pool path that packed weights on first use instead of in model_<m>_pool_prepare before t0), and the
 * helper slice count (evidence that a team entry spread its work). With the codegen executor's IRQ guard on, every
 * slice runs with interrupts masked on its hart, helpers included, as the generated walker's pool did. */
#include "xw.h"
#include "xw_exec_codegen.h"
#include "xw_os.h"

#include <stdatomic.h>
#include <stddef.h>

typedef struct modelblaster_pool_state *modelblaster_pool_t;

static _Atomic unsigned g_helper_slices, g_forks, g_late_packs;
static _Atomic int g_run_window;

typedef struct { void (*fn)(void *, size_t); void *ctx; } shim_ctx;
static void shim_range(void *c_, int64_t i0, int64_t i1, int wid)
{
    const shim_ctx *c = c_;
    const unsigned long k = xw_cg_irq_guard ? xw_os_irq_lock() : 0;
    for (int64_t i = i0; i < i1; i++) c->fn(c->ctx, (size_t)i);
    if (xw_cg_irq_guard) xw_os_irq_unlock(k);
    if (wid) atomic_fetch_add_explicit(&g_helper_slices, 1, memory_order_relaxed);
}

unsigned modelblaster_pool_get_threads_count(modelblaster_pool_t pool)
{
    return pool ? (unsigned)xw_team_size((xw_team *)(void *)pool) : 1u;
}
void modelblaster_pool_parallelize_1d(modelblaster_pool_t pool, void (*fn)(void *ctx, size_t i), void *ctx,
                                      size_t range, unsigned flags)
{
    (void)flags;
    if (!pool) {
        for (size_t i = 0; i < range; i++) fn(ctx, i);
        return;
    }
    shim_ctx c = {fn, ctx};
    if (xw_team_size((xw_team *)(void *)pool) > 1) atomic_fetch_add_explicit(&g_forks, 1, memory_order_relaxed);
    xw_team_parallel((xw_team *)(void *)pool, (int64_t)range, 1, shim_range, &c);
}
modelblaster_pool_t modelblaster_pool_create(int n_workers) { (void)n_workers; return NULL; }
modelblaster_pool_t modelblaster_pool_create_on_harts(int n_workers, const int *harts)
{
    (void)n_workers; (void)harts;
    return NULL;
}
void modelblaster_pool_destroy(modelblaster_pool_t pool) { (void)pool; }

/* run checks (modelblaster_pool.h, A28) */
void modelblaster_pool_set_run_window(int open) { atomic_store(&g_run_window, open); }
void modelblaster_pool_note_late_pack(void)
{
    if (atomic_load(&g_run_window)) atomic_fetch_add(&g_late_packs, 1u);
}
unsigned modelblaster_pool_late_packs(void) { return atomic_load(&g_late_packs); }
unsigned modelblaster_pool_helper_slices(modelblaster_pool_t pool)
{
    (void)pool;
    return atomic_load(&g_helper_slices);
}
/* forks over teams of width > 1 (all teams; the walker's report) */
unsigned xw_mbpool_forks(void) { return atomic_load(&g_forks); }
/* thread controls of the pthread pool: the walker owns the threads, nothing to set */
void modelblaster_pool_set_helper_prio(int prio) { (void)prio; }
void modelblaster_pool_set_irq_guard(modelblaster_pool_t pool, int on) { (void)pool; (void)on; }
int modelblaster_pool_helper_prio(modelblaster_pool_t pool)
{
    (void)pool;
    return -2147483647 - 1;
}
int modelblaster_pool_last_error(void) { return 0; }
