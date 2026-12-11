/* xw_exec_synth.c -- synthetic executor (see xw_exec_synth.h); the arithmetic of the legacy interpreter walker's synth units */
#include "xw_exec_synth.h"
#include "xw_os.h"

#include <stdio.h>
#include <string.h>

static uint64_t lcg(uint64_t x, int n)
{
    for (int k = 0; k < n; k++) x = x * 6364136223846793005ull + 1442695040888963407ull;
    return x;
}
typedef struct { xw_synth_model *m; int u; uint64_t *out; } synth_ctx;
static void synth_range(void *c_, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    synth_ctx *c = c_;
    for (int64_t i = i0; i < i1; i++) c->out[i] = lcg((uint64_t)c->u * 1000003u + (uint64_t)i, c->m->work);
}

void xw_synth_init(xw_synth *s) { memset(s, 0, sizeof *s); }
int xw_synth_add(xw_synth *s, const char *name, int nunits, int work)
{
    if (s->n == XW_SYNTH_MAXM) return -1;
    xw_synth_model *m = &s->m[s->n];
    m->name = name;
    m->nunits = nunits;
    m->work = work;
    return s->n++;
}

int xw_synth_add_spin(xw_synth *s, const char *name, int nunits, int us)
{
    const int i = xw_synth_add(s, name, nunits, 0);
    if (i >= 0) s->m[i].spin_us = us;
    return i;
}

static int sy_model_index(void *ctx, const char *name)
{
    xw_synth *s = ctx;
    for (int i = 0; i < s->n; i++)
        if (!strcmp(s->m[i].name, name)) return i;
    return -1;
}
static int sy_model_for_kind(void *ctx, int model, char letter) { (void)ctx; (void)letter; return model; }
static const char *sy_check(void *ctx, int model, int kind, int accel, int impl, int u0, int u1)
{
    xw_synth *s = ctx;
    (void)kind;
    if (accel) return "entry kind has no implementation of its model";
    if (impl) return "entry impl";
    if (u0 < 0 || u1 > s->m[model].nunits || u0 >= u1) return "entry unit range";
    return NULL;
}
static void sy_run(void *ctx, const xw_call *c)
{
    xw_synth *s = ctx;
    xw_synth_model *m = &s->m[c->model];
    if (m->spin_us > 0) {               /* spin model: wall time only */
        const int64_t until = xw_os_now_ns() + (int64_t)m->spin_us * 1000 * (c->u1 - c->u0);
        while (xw_os_now_ns() < until) xw_breath();
        atomic_fetch_add(&m->units_run, c->u1 - c->u0);
        return;
    }
    for (int u = c->u0; u < c->u1; u++) {
        /* per-call buffer: independent units of one model may run concurrently on different harts */
        uint64_t out[64] = {0};
        synth_ctx sc = {m, u, out};
        xw_team_parallel(c->team, 64, 1, synth_range, &sc);
        long bad = 0;
        for (int i = 0; i < 64; i++) bad += out[i] != lcg((uint64_t)u * 1000003u + (uint64_t)i, m->work);
        if (bad) atomic_fetch_add(&m->bad, bad);
        atomic_fetch_add(&m->units_run, 1);
        xw_breath();
    }
}
static void sy_report(void *ctx)
{
    xw_synth *s = ctx;
    for (int i = 0; i < s->n; i++)
        printf("SYNTH %s bad_items=%ld units_run=%ld\n", s->m[i].name, (long)atomic_exchange(&s->m[i].bad, 0),
               (long)atomic_exchange(&s->m[i].units_run, 0));
}

void xw_synth_exec(xw_synth *s, xw_exec *ex)
{
    memset(ex, 0, sizeof *ex);
    ex->ctx = s;
    ex->model_index = sy_model_index;
    ex->model_for_kind = sy_model_for_kind;
    ex->check_entry = sy_check;
    ex->run = sy_run;
    ex->table_report = sy_report;
}
