/* xw_mbpool_shim.c -- ModelBlaster's pool API (runtime/modelblaster_pool/modelblaster_pool.h) on walker teams.
 * Linked instead of modelblaster_pool.c in canonical-walker builds of codegen models: a pool handle is an xw_team
 * (the executor stores the entry's team in the model state's `pool`), parallelize_1d is one fork-join over it.
 * The walker owns every thread, so create / destroy / gangs are not used on this path (create returns NULL, which
 * the generated wrappers already treat as "run sequentially"). Declarations are local so the shim builds without
 * the ModelBlaster headers. */
#include "xw.h"

#include <stddef.h>

typedef struct modelblaster_pool_state *modelblaster_pool_t;

typedef struct { void (*fn)(void *, size_t); void *ctx; } shim_ctx;
static void shim_range(void *c_, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    const shim_ctx *c = c_;
    for (int64_t i = i0; i < i1; i++) c->fn(c->ctx, (size_t)i);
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
    xw_team_parallel((xw_team *)(void *)pool, (int64_t)range, 1, shim_range, &c);
}
modelblaster_pool_t modelblaster_pool_create(int n_workers) { (void)n_workers; return NULL; }
modelblaster_pool_t modelblaster_pool_create_on_harts(int n_workers, const int *harts)
{
    (void)n_workers; (void)harts;
    return NULL;
}
void modelblaster_pool_destroy(modelblaster_pool_t pool) { (void)pool; }
