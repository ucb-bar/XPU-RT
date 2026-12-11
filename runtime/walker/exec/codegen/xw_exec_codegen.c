/* xw_exec_codegen.c -- codegen executor (see xw_exec_codegen.h) */
#include "xw_exec_codegen.h"
#include "xw_os.h"

#include <string.h>

int xw_cg_irq_guard;

static int cg_model_index(void *ctx, const char *name)
{
    const xw_codegen *g = ctx;
    for (int i = 0; i < g->n; i++)
        if (!strcmp(g->m[i].name, name)) return i;
    const size_t n = strlen(name);
    for (int i = 0; i < g->n; i++)
        if (!strncmp(g->m[i].name, name, n) && g->m[i].name[n] == '@') return i;
    return -1;
}
static int cg_model_for_kind(void *ctx, int model, char letter)
{
    const xw_codegen *g = ctx;
    const char *b = g->m[model].name, *at = strchr(b, '@');
    const size_t n = at ? (size_t)(at - b) : strlen(b);
    for (int i = 0; i < g->n; i++)
        if (!strncmp(g->m[i].name, b, n) && g->m[i].name[n] == '@' && g->m[i].name[n + 1] == letter &&
            !g->m[i].name[n + 2])
            return i;
    return model;
}
static const char *cg_check(void *ctx, int model, int kind, int accel, int impl, int u0, int u1)
{
    const xw_codegen *g = ctx;
    const xw_cg_model *m = &g->m[model];
    if (accel) return "entry kind has no implementation of its model";
    if (m->kinds && !(m->kinds >> kind & 1)) return "entry kind has no implementation of its model";
    if (impl < 0 || impl >= m->n_impls || !m->fns[impl]) return "entry impl";
    if (u0 < 0 || u1 > m->n_units || u0 >= u1) return "entry unit range";
    return NULL;
}
static void cg_run(void *ctx, const xw_call *c)
{
    const xw_codegen *g = ctx;
    const xw_cg_model *m = &g->m[c->model];
    _Alignas(16) unsigned char copy[256];
    void *st = m->state;
    if (m->state_size > 0 && m->state_size <= sizeof copy) {
        memcpy(copy, m->state, m->state_size);
        st = copy;
    }
    if (m->bind) m->bind(st, c->team, c);
    if (c->u0 == 0 && m->job_begin) m->job_begin(st, c);
    const xw_cg_fn *fn = m->fns[c->impl];
    for (int u = c->u0; u < c->u1; u++) {
#if defined(__riscv)
        if (m->fence) __asm__ volatile("fence rw,rw" ::: "memory");
#endif
        if (g->irq_guard) {
            const unsigned long k = xw_os_irq_lock();
            fn[u](st);
            xw_os_irq_unlock(k);
        } else
            fn[u](st);
#if defined(__riscv)
        if (m->fence) __asm__ volatile("fence rw,rw" ::: "memory");
#endif
        xw_breath();
    }
    if (m->entry_end) m->entry_end(st, c);
    if (m->job_end && c->u0 < (m->job_units ? m->job_units : m->n_units) &&
        c->u1 >= (m->job_units ? m->job_units : m->n_units))
        m->job_end(st, c);
}

void xw_codegen_exec(xw_codegen *cg, xw_exec *ex)
{
    memset(ex, 0, sizeof *ex);
    xw_cg_irq_guard = cg->irq_guard;
    ex->ctx = cg;
    ex->model_index = cg_model_index;
    ex->model_for_kind = cg_model_for_kind;
    ex->check_entry = cg_check;
    ex->run = cg_run;
}
