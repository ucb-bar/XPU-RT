/* xw_core.c -- XPU-RT canonical walker core (see xw.h, DESIGN.md).
 *
 * A line-for-line port of the walker half of ModelBlaster's plan interpreter (interp/core/mb_interp_mm.c; ModelBlaster e108f141, plus the
 * MMTABLE 3 IMPL field of vsros-a9-k3-dc16 d31ce30d): teams, done stamps and wakes, the walk loop, walker threads and
 * the watchdog main loop. OS calls go through xw_os.h, model calls through xw_exec. Differences from the legacy interpreter walker, none of
 * which changes the order or the gating of dispatches:
 *   - records are preallocated per walker (masters x epochs) instead of grown with realloc during the walk;
 *   - the start barriers are an atomic counter + wait32 instead of pthread_barrier_t;
 *   - hart kinds, kind letters and proxy CPUs come from an xw_platform instead of hart_kind()/--platform globals.
 */
#include "xw.h"
#include "xw_os.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
int (*xw_nunits_fn)(int model);   /* (suite-ports) set by the executor: units of a model (table U1 -1) */

#ifndef XW_TLS
#define XW_TLS __thread
#endif

/* ---- configuration ---------------------------------------------------------------------------------------------- */
void xw_config_default(xw_config *c)
{
    memset(c, 0, sizeof *c);
    c->tag = "xw";
    c->lane_boost = 1;
    c->spin_ns = 20000;
    c->team_spin_ns = 200000;
    c->breath_ns = 0;
    c->safety_ns = 2000000;
    c->gate_margin_ns = 200000;
    c->t0_lead_ns = 50000000;
    c->grace_s = 5.0;
    c->kill_after_ns = 10000000000LL;
    c->stack_bytes = 64u << 20;
    c->mode_latch_ns = 2000000;
}

static const xw_config *G;          /* the running configuration */

static void plat_defaults(xw_platform *p)
{
    memset(p, 0, sizeof *p);
    for (int h = 0; h < XW_MAXH; h++) {
        p->proxy_cpu[h] = -1;
        p->cpu_of_hart[h] = h;
    }
    /* accelerator proxy harts (the legacy interpreter walker): 16, 17, 19-23 HTP lanes (kind 2, H), 18 GPU (kind 3, G) */
    for (int h = 16; h < XW_MAXH; h++) p->kind[h] = h == 18 ? 3 : 2;
    p->letter[2] = 'H';
    p->letter[3] = 'G';
    p->accel[2] = p->accel[3] = 1;
    p->proxy_cpu[16] = 3;
    p->proxy_cpu[17] = 2;
    p->proxy_cpu[18] = 1;
}
void xw_platform_k3(xw_platform *p)
{
    plat_defaults(p);
    p->name = "k3";
    for (int h = 0; h < 16; h++) p->kind[h] = h >= 8;
    p->letter[0] = 'X';
    p->letter[1] = 'A';
}
void xw_platform_vq(xw_platform *p)
{
    plat_defaults(p);
    p->name = "vq";
    for (int h = 0; h < 16; h++) p->kind[h] = h >= 4;
    p->letter[0] = 'B';
    p->letter[1] = 'L';
}
void xw_platform_flat(xw_platform *p)
{
    plat_defaults(p);
    p->name = "flat";
    for (int h = 0; h < 16; h++) p->kind[h] = 0;
    p->letter[0] = 'C';
    p->letter[1] = 'D';
}

/* ---- time, waits ------------------------------------------------------------------------------------------------- */
static XW_TLS int64_t t_last_block;   /* last time this thread blocked (see rt_breath) */
static XW_TLS uint64_t t_breaths;

static int fx_wait(_Atomic uint32_t *w, uint32_t v, int64_t timeout_ns)
{
    const int r = xw_os_wait32(w, v, timeout_ns);
    if (r <= 0) t_last_block = xw_os_now_ns();     /* slept (woken or timed out) */
    return r < 0 ? -1 : 0;
}
static void sleep_until(int64_t t)
{
    xw_os_sleep_until_ns(t);
    t_last_block = xw_os_now_ns();
}
/* RLIMIT_RTTIME (the K3's guarded RT launcher) counts compute too: under fifo every walker thread sleeps 1 us at an op
 * or fork boundary once breath_ns have passed since it last slept */
static inline void rt_breath(void)
{
    if (!G->breath_ns) return;
    const int64_t now = xw_os_now_ns();
    if (now - t_last_block < G->breath_ns) return;
    xw_os_sleep_ns(1000);
    t_last_block = xw_os_now_ns();
    t_breaths++;
}

void xw_breath(void) { rt_breath(); }

static _Atomic int g_stop;

/* ---- teams (gangs) ----------------------------------------------------------------------------------------------- */
struct xw_team {
    int nw;
    int harts[XW_MAXH];
    _Alignas(64) _Atomic uint32_t sess;     /* token of the open session (futex word of helpers waiting to join) */
    _Atomic uint32_t skip;                  /* token of a session opened in skip mode */
    _Atomic uint32_t close;                 /* token of the closed session */
    _Atomic uint32_t sess_gen;              /* gen at the session's open */
    _Atomic int nsleep_sess;
    _Alignas(64) _Atomic uint32_t gen;      /* fork generation (futex word of helpers between forks) */
    _Atomic int nsleep_gen;
    int64_t n, grain;
    int stat;                               /* this fork's split: 1 static contiguous, 0 dynamic */
    /* team_dyn 4 (k1-vipl): contiguous slices with stealing (worker w owns [n w / nw, n (w + 1) / nw), claims grain units from
     * its front, then from the other slices' fronts) */
    struct { _Alignas(64) _Atomic int64_t next; int64_t end; } sl[XW_MAXW];
    xw_range_fn fn;
    void *ctx;
    _Alignas(64) _Atomic int64_t next;      /* team_dyn: next unclaimed unit of the current fork */
    _Alignas(64) _Atomic uint32_t ndone;    /* helpers done with the current fork (futex word of the master) */
    _Atomic int msleep;
    /* session hand-over: every helper leaves session s before the master opens session s + 1 */
    _Alignas(64) _Atomic uint32_t left;     /* helper departures, monotone (futex word of the master) */
    _Atomic int lsleep;
    uint32_t nopened;                       /* sessions opened (written by the master hart only) */
};

typedef struct {
    uint64_t spins_ok, futex_waits, wakes, safety_to, lost_suspect, forks, fork_sleeps, breaths;
    double cpu_ms;
} xw_cnt;

typedef struct {
    int hart, slot, lane;                   /* slot = hart (shared / proxy walker) or XW_LANE0 + hart (S8 lane) */
    xw_team solo;                           /* width-1 team: the walker's default team */
    _Alignas(64) _Atomic uint32_t wword;    /* own wait word */
    xw_cnt cnt;
    xw_os_thread th;
    int ok;
} xw_walker;

static xw_walker g_w[XW_MAXW];
static XW_TLS xw_cnt *tc;
static XW_TLS xw_team *t_team;              /* current team (solo outside team entries) */

int xw_team_size(const xw_team *T) { return T->nw; }
int xw_team_hart(const xw_team *T, int w) { return w >= 0 && w < T->nw ? T->harts[w] : -1; }
int xw_team_static(void) { return !G->team_dyn || G->team_dyn == 3; }   /* 3: forks of n == width are static (below) */
xw_team *xw_cur_team(void) { return t_team; }
int xw_team_contig(void) { return !G->team_dyn || G->team_dyn == 4; }   /* forks hand out contiguous slices (static, stealing) */

static void team_steal_run(xw_team *T, int wid)
{
    for (int k = 0; k < T->nw; k++) {
        const int v = (wid + k) % T->nw;
        for (;;) {
            const int64_t u = atomic_fetch_add_explicit(&T->sl[v].next, T->grain, memory_order_relaxed);
            if (u >= T->sl[v].end) break;
            T->fn(T->ctx, u, u + T->grain < T->sl[v].end ? u + T->grain : T->sl[v].end, wid);
        }
    }
}
static void team_dyn_run(xw_team *T, int wid)
{
    if (G->team_dyn == 4) { team_steal_run(T, wid); return; }
    /* team_dyn 1: chunks of max(grain, n / 4nw); team_dyn 2 (k1-vipl): chunks of exactly grain, as the plan interpreter's own
     * dynamic pool (--pool 0) claims them */
    const int64_t n = T->n, ch = G->team_dyn >= 2 ? T->grain :
                                 T->grain > n / (4 * T->nw) ? T->grain : (n / (4 * T->nw) > 0 ? n / (4 * T->nw) : 1);
    for (;;) {
        const int64_t i0 = atomic_fetch_add_explicit(&T->next, ch, memory_order_relaxed);
        if (i0 >= n) break;
        T->fn(T->ctx, i0, i0 + ch < n ? i0 + ch : n, wid);
    }
}

void xw_team_parallel(xw_team *T, int64_t n, int64_t grain, xw_range_fn fn, void *ctx)
{
    if (n <= 0) return;
    if (grain < 1) grain = 1;
    if (T->nw == 1 || n <= grain) {
        fn(ctx, 0, n, 0);
        return;
    }
    T->n = n;
    T->grain = grain;
    T->fn = fn;
    T->ctx = ctx;
    T->stat = !G->team_dyn || (G->team_dyn == 3 && n == T->nw);   /* 3 (k1-vipl hybrid): one unit per worker when n == width;
                                                                     published to the helpers by the gen increment below */
    atomic_store_explicit(&T->ndone, 0, memory_order_relaxed);
    atomic_store_explicit(&T->next, 0, memory_order_relaxed);
    if (G->team_dyn == 4)
        for (int w = 0; w < T->nw; w++) { atomic_store_explicit(&T->sl[w].next, n * w / T->nw, memory_order_relaxed); T->sl[w].end = n * (w + 1) / T->nw; }
    atomic_fetch_add_explicit(&T->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&T->nsleep_gen, memory_order_seq_cst) > 0) { xw_os_wake32(&T->gen); tc->wakes++; }
    tc->forks++;
    if (!T->stat) team_dyn_run(T, 0);
    else {
        const int64_t u1 = n / T->nw;
        if (u1 > 0) fn(ctx, 0, u1, 0);
    }
    const uint32_t need = (uint32_t)(T->nw - 1);
    uint32_t d = atomic_load_explicit(&T->ndone, memory_order_acquire);
    if (d == need) return;
    const int64_t t0 = xw_os_now_ns();
    while ((d = atomic_load_explicit(&T->ndone, memory_order_acquire)) != need) {
        if (xw_os_now_ns() - t0 < G->team_spin_ns) { xw_os_relax(); continue; }
        atomic_store_explicit(&T->msleep, 1, memory_order_seq_cst);
        d = atomic_load_explicit(&T->ndone, memory_order_seq_cst);
        if (d != need) { fx_wait(&T->ndone, d, G->safety_ns); tc->fork_sleeps++; }
        atomic_store_explicit(&T->msleep, 0, memory_order_relaxed);
    }
}

static void team_leave(xw_team *T)
{
    atomic_fetch_add_explicit(&T->left, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&T->lsleep, memory_order_seq_cst)) xw_os_wake32(&T->left);
}

/* helper side of a session: serve forks until close; returns 0 when served, 1 when the session was a skip */
static int team_serve(xw_team *T, int wid, uint32_t tok)
{
    int64_t t0 = xw_os_now_ns();
    while (atomic_load_explicit(&T->sess, memory_order_acquire) != tok) {
        if (xw_os_now_ns() - t0 < G->spin_ns) { xw_os_relax(); continue; }
        atomic_fetch_add_explicit(&T->nsleep_sess, 1, memory_order_seq_cst);
        const uint32_t s = atomic_load_explicit(&T->sess, memory_order_seq_cst);
        if (s != tok) { fx_wait(&T->sess, s, G->safety_ns); tc->futex_waits++; }
        atomic_fetch_sub_explicit(&T->nsleep_sess, 1, memory_order_relaxed);
    }
    if (atomic_load_explicit(&T->skip, memory_order_acquire) == tok) { team_leave(T); return 1; }
    uint32_t seen = atomic_load_explicit(&T->sess_gen, memory_order_acquire);
    for (;;) {
        uint32_t g = atomic_load_explicit(&T->gen, memory_order_acquire);
        if (g == seen) {
            t0 = xw_os_now_ns();
            while ((g = atomic_load_explicit(&T->gen, memory_order_acquire)) == seen) {
                if (xw_os_now_ns() - t0 < G->team_spin_ns) { xw_os_relax(); continue; }
                atomic_fetch_add_explicit(&T->nsleep_gen, 1, memory_order_seq_cst);
                g = atomic_load_explicit(&T->gen, memory_order_seq_cst);
                if (g == seen) { fx_wait(&T->gen, seen, G->safety_ns); tc->futex_waits++; }
                atomic_fetch_sub_explicit(&T->nsleep_gen, 1, memory_order_relaxed);
            }
        }
        seen = g;
        if (atomic_load_explicit(&T->close, memory_order_acquire) == tok) { team_leave(T); return 0; }
        const int64_t n = T->n, nw = T->nw;
        if (!T->stat) team_dyn_run(T, wid);
        else {
            const int64_t u0 = n * wid / nw, u1 = n * (wid + 1) / nw;
            if (u1 > u0) T->fn(T->ctx, u0, u1, wid);
        }
        const uint32_t v = atomic_fetch_add_explicit(&T->ndone, 1, memory_order_seq_cst) + 1;
        if (v == (uint32_t)(nw - 1) && atomic_load_explicit(&T->msleep, memory_order_seq_cst)) xw_os_wake32(&T->ndone);
        rt_breath();
    }
}

/* vq-integ2: team prewake body: every worker spins to the absolute time *ctx (CLOCK_MONOTONIC ns) or a stop */
static void spin_to(void *ctx, int64_t u0, int64_t u1, int wid)
{
    (void)u0; (void)u1; (void)wid;
    const int64_t t = *(const int64_t *)ctx;
    while (xw_os_now_ns() < t && !atomic_load_explicit(&g_stop, memory_order_relaxed)) xw_os_relax();
}

static void team_open(xw_team *T, uint32_t tok, int skip)
{
    const uint32_t need = (uint32_t)(T->nw - 1) * T->nopened;
    uint32_t l = atomic_load_explicit(&T->left, memory_order_acquire);
    if (l != need) {
        const int64_t t0 = xw_os_now_ns();
        while ((l = atomic_load_explicit(&T->left, memory_order_acquire)) != need) {
            if (xw_os_now_ns() - t0 < G->spin_ns) { xw_os_relax(); continue; }
            atomic_store_explicit(&T->lsleep, 1, memory_order_seq_cst);
            l = atomic_load_explicit(&T->left, memory_order_seq_cst);
            if (l != need) { fx_wait(&T->left, l, G->safety_ns); tc->futex_waits++; }
            atomic_store_explicit(&T->lsleep, 0, memory_order_relaxed);
        }
    }
    T->nopened++;
    if (skip) atomic_store_explicit(&T->skip, tok, memory_order_relaxed);
    atomic_store_explicit(&T->sess_gen, atomic_load_explicit(&T->gen, memory_order_relaxed), memory_order_relaxed);
    atomic_store_explicit(&T->sess, tok, memory_order_seq_cst);
    if (atomic_load_explicit(&T->nsleep_sess, memory_order_seq_cst) > 0) { xw_os_wake32(&T->sess); tc->wakes++; }
}
static void team_close(xw_team *T, uint32_t tok)
{
    atomic_store_explicit(&T->close, tok, memory_order_relaxed);
    atomic_fetch_add_explicit(&T->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&T->nsleep_gen, memory_order_seq_cst) > 0) { xw_os_wake32(&T->gen); tc->wakes++; }
}

/* ---- table binding ------------------------------------------------------------------------------------------------ */
static void *bind_fail(const xw_config *cfg, const char *what, const char *path)
{
    fprintf(stderr, "%s: %s in %s\n", cfg->tag, what, path);
    return NULL;
}

/* ---- shedding (Q566): node classes and per-entry protection bounds ------------------------------------------------- */
static int shed_class_cfg(const char *spec, const char *node)
{   /* "NODE:CLASS,..." -> CLASS of node, -1 if absent */
    const size_t n = strlen(node);
    for (const char *q = spec; q && *q;) {
        const char *c = strchr(q, ':'), *end = strchr(q, ',');
        if (!end) end = q + strlen(q);
        if (c && c < end && (size_t)(c - q) == n && !strncmp(q, node, n)) {
            int v = 0;
            for (const char *x = c + 1; x < end && *x >= '0' && *x <= '9'; x++) v = v * 10 + (*x - '0');
            return v;
        }
        q = *end ? end + 1 : end;
    }
    return -1;
}

/* classes: --shed-class (cfg) > executor (models file / model kind) > rate-monotonic rank of the rest (shortest
 * deadline = class 1). Bounds: for the master item of each entry with class c >= 1, prot = min over the following
 * items of its list (up to one hyperperiod ahead, wrapping into the next epoch at + H) with class < c of
 * (dl - rem of that item) - (planned durations of the class < c items between); the entry is shed if it would end
 * after base + prot. */
static void shed_bind(xw_table *T, const xw_exec *ex, const xw_config *cfg)
{
    const xw_table_desc *d = T->d;
    T->ncls = xw_os_calloc((size_t)d->nnodes + 1, sizeof(int));
    T->nprot = xw_os_calloc((size_t)d->nnodes + 1, sizeof(uint32_t));
    for (int i = 0; i < d->nnodes; i++) {
        int c = shed_class_cfg(cfg->shed_classes, d->nodes[i].name);
        if (c < 0 && ex->shed_class) c = ex->shed_class(ex->ctx, T->node_model[i]);
        T->ncls[i] = c;
    }
    uint8_t *un = xw_os_calloc((size_t)d->nnodes + 1, 1);     /* unclassed nodes: rate-monotonic rank */
    for (int i = 0; i < d->nnodes; i++) un[i] = T->ncls[i] < 0;
    for (int i = 0; i < d->nnodes; i++) {
        if (!un[i]) continue;
        int rank = 1;               /* 1 + distinct shorter deadlines among the unclassed nodes */
        for (int j = 0; j < d->nnodes; j++) {
            if (!un[j] || !(d->nodes[j].deadline_ms < d->nodes[i].deadline_ms)) continue;
            int first = 1;
            for (int k = 0; k < j; k++)
                if (un[k] && d->nodes[k].deadline_ms == d->nodes[j].deadline_ms) first = 0;
            rank += first;
        }
        T->ncls[i] = rank;
    }
    xw_os_free(un);
    for (int sl = 0; sl < XW_MAXW; sl++) {
        const int n = T->nlist[sl];
        for (int k = 0; k < n; k++) {
            const xw_item *it = &T->list[sl][k];
            if (it->role) continue;
            const int ck = T->ncls[d->ent[it->entry].node];
            if (ck <= 0) continue;
            int64_t acc = 0, best = INT64_MAX;
            for (int j = 1; j < n; j++) {
                const int q = (k + j) % n;
                const int64_t wrap = k + j >= n ? T->H : 0;
                const xw_entry_desc *x = &d->ent[T->list[sl][q].entry];
                const xw_entry_rt *y = &T->e[T->list[sl][q].entry];
                if (T->ncls[x->node] >= ck) continue;
                const int64_t b = wrap + y->dl_ns - y->rem_ns - acc;
                if (b < best) best = b;
                acc += y->dur_ns;
            }
            T->e[it->entry].prot_ns = best;
        }
    }
}

xw_table *xw_table_bind(const xw_table_desc *d, const xw_exec *ex, const xw_platform *pf, const xw_config *cfg)
{
    xw_table *T = xw_os_calloc(1, sizeof *T);
    const char *path = d->path ? d->path : "(table)";
    T->d = d;
    if (d->version < 1 || d->version > 3) return bind_fail(cfg, "table version", path);
    T->node_model = xw_os_calloc((size_t)d->nnodes + 1, sizeof(int));
    for (int i = 0; i < d->nnodes; i++) {
        if (d->version < 2 && d->nodes[i].lane) return bind_fail(cfg, "node lane", path);
        if (d->nodes[i].lane < 0) return bind_fail(cfg, "node lane", path);
        T->node_model[i] = ex->model_index(ex->ctx, d->nodes[i].model);
        if (T->node_model[i] < 0) {
            fprintf(stderr, "%s: no model %s\n", cfg->tag, d->nodes[i].model);
            return NULL;
        }
    }
    T->e = xw_os_calloc((size_t)d->nent + 1, sizeof(xw_entry_rt));
    for (int i = 0; i < d->nent; i++) {
        const xw_entry_desc *e = &d->ent[i];
        xw_entry_rt *r = &T->e[i];
        if (e->id != i || e->ncpu < 1 || e->ncpu > XW_MAXH) return bind_fail(cfg, "entry line", path);
        for (int c = 0; c < e->ncpu; c++)
            if (e->cpus[c] < 0 || e->cpus[c] >= XW_MAXH) return bind_fail(cfg, "entry cpus", path);
        if (e->npred < 0 || e->npred > XW_MAXPRED) return bind_fail(cfg, "entry preds", path);
        for (int p = 0; p < e->npred; p++)
            if (e->pred[p] < 0 || e->pred[p] >= d->nent || e->eoff[p] < 0) return bind_fail(cfg, "entry pred", path);
        if (e->node < 0 || e->node >= d->nnodes || e->job < 0 || e->job >= d->njobs + 1)
            return bind_fail(cfg, "entry line", path);
        if (e->impl < 0 || (d->version < 3 && e->impl)) return bind_fail(cfg, "entry impl", path);
        r->kind = pf->kind[e->cpus[0]];
        for (int c = 1; c < e->ncpu; c++)
            if (pf->kind[e->cpus[c]] != r->kind) return bind_fail(cfg, "entry spans two kinds", path);
        if (pf->accel[r->kind] && e->ncpu != 1) return bind_fail(cfg, "accelerator entry wider than one lane", path);
        r->model = ex->model_for_kind(ex->ctx, T->node_model[e->node], pf->letter[r->kind]);
        r->impl = e->impl;
        if (e->u1 == -1 && xw_nunits_fn) ((xw_entry_desc *)e)->u1 = xw_nunits_fn(r->model);   /* (suite-ports) U1 -1 = the job end */
        const char *why = ex->check_entry(ex->ctx, r->model, r->kind, pf->accel[r->kind], e->impl, e->u0, e->u1);
        if (why) return bind_fail(cfg, why, path);
        r->start_ns = (int64_t)(e->start_ms * 1e6);
        r->rem_ns = (int64_t)(e->rem_ms * 1e6);
        r->dl_ns = (int64_t)(e->dl_ms * 1e6);
        r->dur_ns = (int64_t)(e->dur_ms * 1e6);
        r->prot_ns = INT64_MAX;
    }
    for (int i = 0; i < d->nlists; i++) {
        const xw_list_desc *L = &d->lists[i];
        const int lab = L->label, n = L->n;
        if (n < 0) return bind_fail(cfg, "list line", path);
        for (int k = 0; k < n; k++)
            if (L->ids[k] < 0 || L->ids[k] >= d->nent) return bind_fail(cfg, "list entry", path);
        /* S8 lane lists (A16a): label 32 + h; in a version >= 2 table, label 16 + h holding lane-node entries is the
         * deployed A16a form (proxy-hart lists hold no lane-node entries) */
        int h = lab, lane = 0;
        if (lab >= XW_LANE_FILE0 && lab < XW_LANE_FILE0 + XW_NCPUH) { h = lab - XW_LANE_FILE0; lane = 1; }
        else if (d->version >= 2 && lab >= 16 && lab < 32 && n > 0 && d->nodes[d->ent[L->ids[0]].node].lane) {
            h = lab - 16;
            lane = 1;
        } else if (lab < 0 || lab >= XW_MAXH) return bind_fail(cfg, "list line", path);
        const int slot = lane ? XW_LANE0 + h : h;
        if (T->list[slot]) return bind_fail(cfg, "two lists for one walker", path);
        T->list[slot] = xw_os_calloc((size_t)n + 1, sizeof(xw_item));
        T->nlist[slot] = n;
        int nmaster = 0;
        for (int k = 0; k < n; k++) {
            const int e = L->ids[k];
            const xw_entry_desc *x = &d->ent[e];
            if (lane && (x->ncpu != 1 || !d->nodes[x->node].lane)) return bind_fail(cfg, "lane list entry", path);
            if (!lane && d->nodes[x->node].lane) return bind_fail(cfg, "lane node entry in a shared list", path);
            T->list[slot][k].entry = e;
            T->list[slot][k].role = x->cpus[0] != h;
            int w = -1;
            for (int c = 0; c < x->ncpu; c++)
                if (x->cpus[c] == h) w = c;
            if (w < 0) return bind_fail(cfg, "hart not in entry", path);
            T->list[slot][k].wid = w;
            nmaster += T->list[slot][k].role == 0;
        }
        T->caprec[slot] = nmaster * (cfg->mode_epochs > 0 ? cfg->mode_epochs : (d->epochs > 0 ? d->epochs : 0));
        T->rec[slot] = xw_os_calloc((size_t)T->caprec[slot] + 1, sizeof(xw_rec));
    }
    /* teams: one per distinct CPU set of width > 1 */
    T->teams = xw_os_calloc((size_t)d->nent + 1, sizeof(xw_team));
    for (int i = 0; i < d->nent; i++) {
        const xw_entry_desc *e = &d->ent[i];
        xw_entry_rt *r = &T->e[i];
        r->team = -1;
        if (e->ncpu == 1) continue;
        int hv[XW_MAXH];
        for (int c = 0; c < e->ncpu; c++) hv[c] = e->cpus[c];
        for (int t = 0; t < T->nteams && r->team < 0; t++)
            if (T->teams[t].nw == e->ncpu && !memcmp(T->teams[t].harts, hv, sizeof(int) * (size_t)e->ncpu)) r->team = t;
        if (r->team < 0) {
            r->team = T->nteams++;
            T->teams[r->team].nw = e->ncpu;
            memcpy(T->teams[r->team].harts, hv, sizeof(int) * (size_t)e->ncpu);
        }
    }
    T->done = xw_os_calloc((size_t)d->nent + 1, sizeof(uint32_t));
    T->wmask = xw_os_calloc((size_t)d->nent + 1, sizeof(uint64_t));
    T->drop = xw_os_calloc((size_t)d->njobs + 1, sizeof(uint32_t));
    T->H = (int64_t)(d->hyper_ms * 1e6);
    shed_bind(T, ex, cfg);
    return T;
}

/* ---- done stamps and wakes --------------------------------------------------------------------------------------- */
static void publish(xw_table *T, int e, uint32_t v)
{
    atomic_store_explicit(&T->done[e], v, memory_order_seq_cst);
    uint64_t m = atomic_load_explicit(&T->wmask[e], memory_order_seq_cst);
    while (m) {
        const int h = __builtin_ctzll(m);
        m &= m - 1;
        atomic_fetch_add_explicit(&g_w[h].wword, 1, memory_order_seq_cst);
        xw_os_wake32(&g_w[h].wword);
        tc->wakes++;
    }
}

static void wait_done(xw_table *T, xw_walker *me, int e, uint32_t need)
{
    if (atomic_load_explicit(&T->done[e], memory_order_acquire) >= need) return;
    const int64_t t0 = xw_os_now_ns();
    while (xw_os_now_ns() - t0 < G->spin_ns)
        if (atomic_load_explicit(&T->done[e], memory_order_acquire) >= need) { me->cnt.spins_ok++; return; }
    atomic_fetch_or_explicit(&T->wmask[e], 1ull << me->slot, memory_order_seq_cst);
    for (;;) {
        const uint32_t w = atomic_load_explicit(&me->wword, memory_order_seq_cst);
        if (atomic_load_explicit(&T->done[e], memory_order_seq_cst) >= need) break;
        me->cnt.futex_waits++;
        if (fx_wait(&me->wword, w, G->safety_ns) < 0) {
            me->cnt.safety_to++;
            if (atomic_load_explicit(&T->done[e], memory_order_seq_cst) >= need) me->cnt.lost_suspect++;
        }
    }
    atomic_fetch_and_explicit(&T->wmask[e], ~(1ull << me->slot), memory_order_seq_cst);
}

static void record(xw_table *T, xw_walker *me, int e, int ep, int64_t st, int64_t en, int status)
{
    const int s = me->slot;
    if (T->nrec[s] >= T->caprec[s]) return;     /* cannot happen: one record per master item and epoch */
    T->rec[s][T->nrec[s]++] = (xw_rec){e, ep, st, en, (int16_t)xw_os_cur_cpu(), (int16_t)status};
}

/* ---- the walk ---------------------------------------------------------------------------------------------------- */
static const xw_exec *g_ex;
static const xw_platform *g_pf;

static int g_nwalkers, g_ntab;              /* (defined again below; tentative) */
static xw_table **g_tabs;
static int64_t g_t0_ns;
/* vq-integ mode run state (cfg->mode_epochs > 0) */
static _Atomic int *g_mode_of;              /* [g]: latched mode of epoch g (-1 = not yet) */
static _Atomic int64_t *g_mode_base;        /* [g]: base of epoch g (ns) */
static int64_t *g_mode_latch, *g_mode_reqt;   /* [g]: latch time, time of the request behind it */
static _Atomic int g_mode_req = -1;         /* latest xw_mode_request */
static _Atomic int64_t g_mode_req_t;
static _Atomic int g_mode_run;
static _Atomic int64_t g_mode_last_latch;   /* highest latched epoch + 1 (main loop) */

void xw_stop_request(void) { atomic_store(&g_stop, 1); }
static void sleep_until_or_stop(int64_t t)
{
    while (!atomic_load(&g_stop)) {
        const int64_t now = xw_os_now_ns();
        if (now >= t) return;
        xw_os_sleep_ns(t - now > 10000000 ? 10000000 : t - now);
    }
}
void xw_mode_request(int mode, int prewarm)
{
    if (!atomic_load_explicit(&g_mode_run, memory_order_acquire)) return;
    const int old = atomic_exchange_explicit(&g_mode_req, mode, memory_order_acq_rel);
    if (old != mode) atomic_store_explicit(&g_mode_req_t, xw_os_now_ns(), memory_order_release);
    if (prewarm && old != mode && g_ex && g_ex->mode_prewarm) g_ex->mode_prewarm(g_ex->ctx, mode);
}
int xw_mode_trace(int g, int *mode, int64_t *base_ns, int64_t *latch_ns, int64_t *req_ns)
{
    if (!g_mode_of || g < 0 || g >= G->mode_epochs) return -1;
    *mode = atomic_load(&g_mode_of[g]);
    *base_ns = atomic_load(&g_mode_base[g]);
    *latch_ns = g_mode_latch[g];
    *req_ns = g_mode_reqt[g];
    return *mode < 0 ? -1 : 0;
}

/* one epoch of table T on walker me: gates at base + start; cross-epoch preds (eoff > 0) wait only if their epoch ran
 * this table (tix; -1 = not a mode run: always) */
static void walk_epoch(xw_table *T, xw_walker *me, int ep, int64_t base, int tix)
{
    const xw_table_desc *D = T->d;
    const int h = me->slot, n = T->nlist[h];
    const int64_t H = T->H;
    const int64_t margin = G->gate_margin_ns > xw_os_sleep_slack_ns() ? G->gate_margin_ns : xw_os_sleep_slack_ns();
    const uint32_t v = (uint32_t)ep + 1;
    for (int k = 0; k < n; k++) {
        const xw_item *it = &T->list[h][k];
        const xw_entry_desc *e = &D->ent[it->entry];
        const xw_entry_rt *r = &T->e[it->entry];
        xw_team *tm = r->team >= 0 ? &T->teams[r->team] : NULL;
        const uint32_t tok = (uint32_t)(ep + 1) * (uint32_t)D->nent + (uint32_t)e->id + 1u;
        if (it->role == 1) {
            team_serve(tm, it->wid, tok);
            continue;
        }
        if (tix >= 0 && ep > 0) {          /* mode run, first epoch after a switch: a model's jobs of the previous mode's
                                               table (epoch ep - 1) finish before this table runs the same model (one
                                               context / state per model; instance order across the switch) */
            const int pm = atomic_load_explicit(&g_mode_of[ep - 1], memory_order_acquire);
            if (pm != tix) {
                xw_table *A = g_tabs[pm];
                for (int q = 0; q < A->d->nent; q++)
                    if (A->e[q].model == r->model) wait_done(A, me, q, (uint32_t)ep);
            }
        }
        for (int p = 0; p < e->npred; p++) {
            const int ne = ep - e->eoff[p];
            if (ne >= 0 && (tix < 0 || e->eoff[p] == 0 || atomic_load_explicit(&g_mode_of[ne], memory_order_acquire) == tix))
                wait_done(T, me, e->pred[p], (uint32_t)ne + 1);
        }
        int status = 0, opened = 0, why = 0;
        /* Q566: a sheddable root entry the shed rules would drop at its gate is dropped now, without waiting for the
         * gate (an infeasible plan's late gates must not hold the list; the rules give the same answer at any later time) */
        if (G->shed && H > 0 && e->root && T->ncls[e->node] > 0 &&
            atomic_load_explicit(&T->drop[e->job], memory_order_acquire) != v) {
            const int64_t now = xw_os_now_ns(), t = now > base + r->start_ns ? now : base + r->start_ns;
            why = t + r->rem_ns > base + r->dl_ns ? 1 : (r->prot_ns != INT64_MAX && t + r->dur_ns > base + r->prot_ns ? 2 : 0);
        }
        if (e->root && H > 0 && !why && !atomic_load_explicit(&g_stop, memory_order_relaxed)) {
            const int64_t gate = base + r->start_ns;
            /* vq-integ2: team prewake (xw_exec.team_prewake_ns): open the session `lead` before the gate, team spins to it */
            const int64_t lead = tm && g_ex->team_prewake_ns ? g_ex->team_prewake_ns(g_ex->ctx, r->model) : 0;
            if (lead > 0 && xw_os_now_ns() < gate - margin) {
                if (xw_os_now_ns() < gate - lead) sleep_until(gate - lead);
                team_open(tm, tok, 0);
                t_team = tm;
                opened = 1;
                if (g_ex->team_prewake) g_ex->team_prewake(g_ex->ctx, r->model);
                xw_team_parallel(tm, tm->nw, 1, spin_to, (void *)&gate);
            }
            /* early device wakeup (Q351): the executor may send its accelerator a wakeup ahead of the release and
             * return at about the gate (xw_exec.release_wait) */
            if (g_ex->release_wait && g_pf->accel[r->kind] && xw_os_now_ns() < gate - margin)
                g_ex->release_wait(g_ex->ctx, r->model, r->kind, gate);
            if (xw_os_now_ns() < gate - margin) sleep_until(gate - margin);
            while (xw_os_now_ns() < gate && !atomic_load_explicit(&g_stop, memory_order_relaxed)) xw_os_relax();
        }
        const int64_t st = xw_os_now_ns();
        if (atomic_load_explicit(&g_stop, memory_order_relaxed)) status = 3;
        else if (atomic_load_explicit(&T->drop[e->job], memory_order_acquire) == v) status = 1;
        else if (G->shed && H > 0) {
            /* Q566 priority shedding: a sheddable job (class >= 1) whose remaining work would miss its deadline, or
             * whose entry would push a later lower-class entry of this list past its latest start (prot); a protected
             * job (class 0) only once its deadline has passed (a stale output) */
            const int cls = T->ncls[e->node];
            if (!why) why = (cls > 0 ? st + r->rem_ns > base + r->dl_ns : st > base + r->dl_ns) ? 1
                          : (cls > 0 && r->prot_ns != INT64_MAX && st + r->dur_ns > base + r->prot_ns ? 2 : 0);
            if (why) {
                status = 2;
                if (why == 2) atomic_fetch_add_explicit(&T->nprot[e->node], 1, memory_order_relaxed);
                atomic_store_explicit(&T->drop[e->job], v, memory_order_release);
            }
        }
        if (status) {
            if (tm && opened) {
                t_team = &me->solo;
                team_close(tm, tok);
            } else if (tm) team_open(tm, tok, 1);
            const int64_t en = xw_os_now_ns();
            publish(T, e->id, v);
            record(T, me, e->id, ep, st, en, status);
            continue;
        }
        if (tm && !opened) {
            team_open(tm, tok, 0);
            t_team = tm;
        }
        const xw_call call = {r->model, r->kind, r->impl, e->u0, e->u1, e->id, e->node, e->inst, e->group,
                              e->job, ep, tm ? tm : &me->solo};
        g_ex->run(g_ex->ctx, &call);
        if (tm) {
            t_team = &me->solo;
            team_close(tm, tok);
        }
        const int64_t en = xw_os_now_ns();
        publish(T, e->id, v);
        record(T, me, e->id, ep, st, en, 0);
    }
}

/* ---- slip-ahead (hw-suite H26 (c) xsa; opt-in XW_SLIP_AHEAD=1, off by default: walk_epoch above is the default path) ----
 * A hard periodic entry (node period < hyper_ms) whose gate (base + start) has passed and whose preds are done may run on a
 * lane before the non-periodic items that precede it in that lane's list and have not started (no preemption: decisions
 * only at item boundaries). A lane's candidate is its first not-run periodic item P with only non-periodic, not-started
 * items before it (P may also be its next item). A team entry starts when all its lanes are at a boundary: P commits (under
 * one lock) when every other lane of P is idle at a boundary with candidate P, and every lane of P then runs it next; a lane
 * keeps holding while each other lane of P is either that or busy inside an item, and otherwise continues in order (an idle
 * lane with another candidate may need the held items). Items started in order are joined in list order (no slip into
 * them), and an in-order start waits while a lane of the item is committed to a slip placed after it (sa_may_start).
 * In-order starts mark the entry started under the same lock, so a commit and a team open cannot race; a lane whose
 * range before P holds a started item serves that item first. Pred / session / gate waits poll (XW_SLIP_POLL_US, 50 us)
 * with the slip check in between. Every out-of-order run is logged (XWSLIP lines after the RESULT line). Not with
 * shedding, mode runs or inline single-walker builds. */
typedef struct { int32_t ep, entry, skipped, nskip; int64_t t; } xw_slip;
typedef struct { int32_t ep, entry, per; int64_t t0, t1; } xw_hold;   /* xsa-la: entry held for periodic item per */
typedef struct {
    uint8_t *per;                       /* per node: hard periodic */
    _Atomic uint32_t *started;          /* per entry: epoch + 1 once its master started it or a slip committed it */
    _Atomic uint32_t *committed;        /* per entry: epoch + 1 once a slip committed it (every lane of it runs it next) */
    uint8_t *ran[XW_MAXW];              /* per walker slot: list items run in the current epoch (written under g_sa_lk) */
    xw_slip *slip[XW_MAXW];
    int nslip[XW_MAXW], capslip[XW_MAXW];
    xw_hold *hold[XW_MAXW];
    int nhold[XW_MAXW], caphold[XW_MAXW];
} xw_sa_tab;
static int g_sa;                        /* slip-ahead on (XW_SLIP_AHEAD) */
static int g_sa_la;                     /* xsa-la lookahead hold on (XW_SLIP_LOOKAHEAD, with XW_SLIP_AHEAD) */
static int64_t g_sa_poll_ns = 50000;
static xw_sa_tab *g_sat;                /* per table index */
static _Atomic uint32_t g_sa_lk;       /* 0 free, 1 held, 2 held + waiters (futex: FIFO walkers may share a CPU) */
/* per walker slot, written under g_sa_lk */
static const xw_table *g_sa_tab[XW_MAXW];   /* table of the slot's current epoch */
static uint32_t g_sa_ev[XW_MAXW];       /* epoch + 1 of the slot's current epoch */
static int g_sa_k[XW_MAXW];             /* first not-run item of that epoch */
static int g_sa_busy[XW_MAXW];          /* inside an item */
static int g_sa_cur[XW_MAXW];           /* list position of that item */

static void sa_lock(void)
{
    uint32_t c = 0;
    for (int i = 0; i < 64; i++) {
        c = 0;
        if (atomic_compare_exchange_strong_explicit(&g_sa_lk, &c, 1, memory_order_acquire, memory_order_relaxed)) return;
        xw_os_relax();
    }
    if (c != 2) c = atomic_exchange_explicit(&g_sa_lk, 2, memory_order_acquire);
    while (c != 0) {
        xw_os_wait32(&g_sa_lk, 2, 1000000);
        c = atomic_exchange_explicit(&g_sa_lk, 2, memory_order_acquire);
    }
}
static void sa_unlock(void)
{
    if (atomic_fetch_sub_explicit(&g_sa_lk, 1, memory_order_release) != 1) {
        atomic_store_explicit(&g_sa_lk, 0, memory_order_release);
        xw_os_wake32(&g_sa_lk);
    }
}
static int sa_slot(const xw_table_desc *D, const xw_entry_desc *e, int c)
{
    return D->nodes[e->node].lane ? XW_LANE0 + e->cpus[c] : e->cpus[c];
}
static XW_TLS uint64_t t_sa_wk;          /* walker slots to wake once the lock is released */
static void sa_wake(int s) { t_sa_wk |= 1ull << s; }
static void sa_unlock_wake(void)
{
    uint64_t m = t_sa_wk;
    t_sa_wk = 0;
    sa_unlock();
    while (m) {
        const int s = __builtin_ctzll(m);
        m &= m - 1;
        atomic_fetch_add_explicit(&g_w[s].wword, 1, memory_order_seq_cst);
        xw_os_wake32(&g_w[s].wword);
    }
}
static int sa_preds_done(const xw_table *T, const xw_entry_desc *e, int ep)
{
    for (int p = 0; p < e->npred; p++) {
        const int ne = ep - e->eoff[p];
        if (ne >= 0 && atomic_load_explicit(&T->done[e->pred[p]], memory_order_acquire) < (uint32_t)ne + 1) return 0;
    }
    return 1;
}
/* first not-run periodic item j >= k of lane h with only non-periodic, not-started items before it in [k, j); -1 */
static int sa_cand(const xw_table *T, const xw_sa_tab *S, int h, int k, const uint8_t *ran, uint32_t v)
{
    const xw_table_desc *D = T->d;
    for (int j = k; j < T->nlist[h]; j++) {
        if (ran[j]) continue;
        const int e = T->list[h][j].entry;
        if (S->per[D->ent[e].node]) return j;
        if (atomic_load_explicit(&S->started[e], memory_order_acquire) == v) return -1;
    }
    return -1;
}
enum { SA_NONE, SA_HOLD, SA_RUN };
/* under g_sa_lk */
static int sa_eval(xw_table *T, xw_sa_tab *S, xw_walker *me, int ep, int64_t base, int k, const uint8_t *ran, int *jout)
{
    const xw_table_desc *D = T->d;
    const int h = me->slot;
    const uint32_t v = (uint32_t)ep + 1;
    const int j = atomic_load_explicit(&g_stop, memory_order_relaxed) ? -1 : sa_cand(T, S, h, k, ran, v);
    if (j < 0) return SA_NONE;
    const xw_item *it = &T->list[h][j];
    const xw_entry_desc *e = &D->ent[it->entry];
    if (atomic_load_explicit(&S->committed[e->id], memory_order_acquire) == v) { *jout = j; return SA_RUN; }
    /* started in order by its master: no slip into it; a lane reaches it in its own list order */
    if (atomic_load_explicit(&S->started[e->id], memory_order_acquire) == v) return SA_NONE;
    if (!sa_preds_done(T, e, ep) || (e->root && T->H > 0 && xw_os_now_ns() < base + T->e[e->id].start_ns)) return SA_NONE;
    int all = 1, hold = 1;
    for (int c = 0; c < e->ncpu; c++) {
        const int s = sa_slot(D, e, c);
        if (s == h) continue;
        if (g_sa_busy[s]) { all = 0; continue; }
        if (g_sa_tab[s] == T && g_sa_ev[s] == v) {
            const int js = sa_cand(T, S, s, g_sa_k[s], S->ran[s], v);
            if (js >= 0 && T->list[s][js].entry == e->id) continue;
        }
        all = hold = 0;
    }
    if (all) {
        atomic_store_explicit(&S->committed[e->id], v, memory_order_release);
        atomic_store_explicit(&S->started[e->id], v, memory_order_release);
        for (int c = 0; c < e->ncpu; c++) {
            const int s = sa_slot(D, e, c);
            if (s != h) sa_wake(s);
        }
        *jout = j;
        return SA_RUN;
    }
    if (hold) return SA_HOLD;
#ifdef XW_SA_DEBUG
    fprintf(stderr, "SADBG ep %d lane %d k %d P %d withdraw:", ep, h, k, e->id);
    for (int c = 0; c < e->ncpu; c++) { const int s = sa_slot(D, e, c); fprintf(stderr, " [%d b%d ev%u k%d]", s, g_sa_busy[s], g_sa_ev[s], g_sa_k[s]); }
    fprintf(stderr, "\n");
#endif
    return SA_NONE;
}
/* under g_sa_lk: may walker `me` start item N (its next item, in order) now? Not while another lane of N is inside, or is about
 * to run, a committed slip placed after N in that lane's list: every lane of a committed item must run it next, and a started
 * N in front of it would make that lane serve N first while the item's other lanes wait inside it (a cycle; K1 job b09861).
 * Lanes of another epoch come to N in order. */
static int sa_may_start(const xw_table *T, const xw_sa_tab *S, const xw_walker *me, const xw_entry_desc *N, uint32_t v)
{
    const xw_table_desc *D = T->d;
    for (int c = 0; c < N->ncpu; c++) {
        const int s = sa_slot(D, N, c);
        if (s == me->slot || g_sa_tab[s] != T || g_sa_ev[s] != v) continue;
        int pos = -1;
        for (int q = g_sa_k[s]; q < T->nlist[s] && pos < 0; q++)
            if (T->list[s][q].entry == N->id) pos = q;
        if (pos < 0) continue;
        if (g_sa_busy[s]) {
            if (g_sa_cur[s] > pos) return 0;
            continue;
        }
        const int js = sa_cand(T, S, s, g_sa_k[s], S->ran[s], v);
        if (js > pos && atomic_load_explicit(&S->committed[T->list[s][js].entry], memory_order_acquire) == v) return 0;
    }
    return 1;
}
/* xsa-la (under g_sa_lk): a non-periodic item N may not start in order while, on any lane of N, that lane's next periodic
 * item P (first not-run hard periodic item of its list this epoch, a gated root) has its gate inside (now, now + N's planned
 * duration]; returns that earliest gate (0 = no hold) and P in *per. */
static int64_t sa_la_until(const xw_table *T, const xw_sa_tab *S, const xw_entry_desc *N, uint32_t v, int64_t base, int64_t now, int *per)
{
    const xw_table_desc *D = T->d;
    if (!g_sa_la || S->per[N->node] || T->H <= 0) return 0;
    const int64_t end = now + T->e[N->id].dur_ns;
    int64_t until = 0;
    for (int c = 0; c < N->ncpu; c++) {
        const int s = sa_slot(D, N, c);
        if (g_sa_tab[s] != T || g_sa_ev[s] != v) continue;
        for (int q = g_sa_k[s]; q < T->nlist[s]; q++) {
            if (S->ran[s][q]) continue;
            const xw_entry_desc *P = &D->ent[T->list[s][q].entry];
            if (!S->per[P->node]) continue;
            if (P->root) {
                const int64_t g = base + T->e[P->id].start_ns;
                if (g > now && g <= end && (!until || g < until)) { until = g; *per = P->id; }
            }
            break;
        }
    }
    return until;
}
/* the master's dispatch of one item (walk_epoch's body after the gate, without shedding) */
static void sa_master(xw_table *T, xw_walker *me, int k, int ep, int64_t st)
{
    const xw_table_desc *D = T->d;
    const xw_item *it = &T->list[me->slot][k];
    const xw_entry_desc *e = &D->ent[it->entry];
    const xw_entry_rt *r = &T->e[it->entry];
    xw_team *tm = r->team >= 0 ? &T->teams[r->team] : NULL;
    const uint32_t v = (uint32_t)ep + 1;
    const uint32_t tok = (uint32_t)(ep + 1) * (uint32_t)D->nent + (uint32_t)e->id + 1u;
    int status = 0;
    if (atomic_load_explicit(&g_stop, memory_order_relaxed)) status = 3;
    else if (atomic_load_explicit(&T->drop[e->job], memory_order_acquire) == v) status = 1;
    if (status) {
        if (tm) team_open(tm, tok, 1);
        const int64_t en = xw_os_now_ns();
        publish(T, e->id, v);
        record(T, me, e->id, ep, st, en, status);
        return;
    }
    if (tm) {
        team_open(tm, tok, 0);
        t_team = tm;
    }
    const xw_call call = {r->model, r->kind, r->impl, e->u0, e->u1, e->id, e->node, e->inst, e->group,
                          e->job, ep, tm ? tm : &me->solo};
    g_ex->run(g_ex->ctx, &call);
    if (tm) {
        t_team = &me->solo;
        team_close(tm, tok);
    }
    const int64_t en = xw_os_now_ns();
    publish(T, e->id, v);
    record(T, me, e->id, ep, st, en, 0);
}
static void sa_poll_wait(xw_table *T, xw_walker *me, int pe, int ep, int64_t until)
{   /* sleep on the walker's wait word until woken, `until` or the poll period; pe >= 0: register for that entry's done */
    const int64_t now = xw_os_now_ns();
    int64_t to = g_sa_poll_ns;
    if (until > 0 && until - now < to) to = until - now;
    if (to <= 0) return;
    const uint32_t w = atomic_load_explicit(&me->wword, memory_order_seq_cst);
    if (pe >= 0) {
        atomic_fetch_or_explicit(&T->wmask[pe], 1ull << me->slot, memory_order_seq_cst);
        if (atomic_load_explicit(&T->done[pe], memory_order_seq_cst) < (uint32_t)ep + 1) { fx_wait(&me->wword, w, to); me->cnt.futex_waits++; }
        atomic_fetch_and_explicit(&T->wmask[pe], ~(1ull << me->slot), memory_order_seq_cst);
    } else {
        fx_wait(&me->wword, w, to);
        me->cnt.futex_waits++;
    }
#ifdef XW_SA_DEBUG
    static int dbg = -1;   /* test only: widen the race windows after every poll wake */
    if (dbg < 0) dbg = getenv("XW_SA_DBG_DELAY_US") ? atoi(getenv("XW_SA_DBG_DELAY_US")) : 0;
    if (dbg > 0) xw_os_sleep_ns((int64_t)dbg * 1000);
#endif
}
static void walk_epoch_sa(xw_table *T, xw_sa_tab *S, xw_walker *me, int ep, int64_t base)
{
    const xw_table_desc *D = T->d;
    const int h = me->slot, n = T->nlist[h];
    const int64_t H = T->H;
    const int64_t margin = G->gate_margin_ns > xw_os_sleep_slack_ns() ? G->gate_margin_ns : xw_os_sleep_slack_ns();
    const uint32_t v = (uint32_t)ep + 1;
    uint8_t *ran = S->ran[h];
    int k = 0;
    sa_lock();
    if (n) memset(ran, 0, (size_t)n);
    g_sa_tab[h] = T; g_sa_ev[h] = v; g_sa_k[h] = 0;
    sa_unlock();
    for (;;) {
        if (k >= n) break;
        const xw_item *ik = &T->list[h][k];
        const xw_entry_desc *ek = &D->ent[ik->entry];
        const xw_entry_rt *rk = &T->e[ik->entry];
        const int64_t gate = ek->root && H > 0 ? base + rk->start_ns : 0;
        int j = -1, prewoke = 0, la_per = -1;
        int64_t la_until = 0, la_t0 = 0;
        const int64_t t_spin = xw_os_now_ns();
        for (;;) {
            sa_lock();
            int act = sa_eval(T, S, me, ep, base, k, ran, &j);
            if (act == SA_NONE) {
                const int64_t now = xw_os_now_ns();
                if (ik->role == 0) {
                    la_until = 0;
                    if (sa_preds_done(T, ek, ep) && (!gate || now >= gate || atomic_load_explicit(&g_stop, memory_order_relaxed)) &&
                        sa_may_start(T, S, me, ek, v) &&
                        (atomic_load_explicit(&g_stop, memory_order_relaxed) || !(la_until = sa_la_until(T, S, ek, v, base, now, &la_per)))) {
                        atomic_store_explicit(&S->started[ek->id], v, memory_order_release);
                        for (int c = 1; c < ek->ncpu; c++) sa_wake(sa_slot(D, ek, c));
                        j = k;
                        act = SA_RUN;
                    }
                } else if (atomic_load_explicit(&S->started[ek->id], memory_order_acquire) == v) {
                    j = k;
                    act = SA_RUN;
                }
            }
            if (act == SA_RUN) { g_sa_busy[h] = 1; g_sa_cur[h] = j; }
            sa_unlock_wake();
            if (la_until && !la_t0) la_t0 = xw_os_now_ns();
            if (act == SA_RUN) break;
            if (act == SA_NONE && la_until) {   /* xsa-la: hold the in-order start until P's gate */
                sa_poll_wait(T, me, -1, ep, la_until);
                continue;
            }
            /* wait: the spin phase first, then poll; the last gate margin of an in-order root master is spun */
            const int64_t now = xw_os_now_ns();
            if (act == SA_NONE && ik->role == 0 && sa_preds_done(T, ek, ep) && gate && now < gate) {
                const xw_team *tm = rk->team >= 0 ? &T->teams[rk->team] : NULL;
                (void)tm;
                if (!prewoke && g_ex->release_wait && g_pf->accel[rk->kind] && now < gate - margin) {
                    prewoke = 1;
                    g_ex->release_wait(g_ex->ctx, rk->model, rk->kind, gate);
                    continue;
                }
                if (now >= gate - margin) {
                    while (xw_os_now_ns() < gate && !atomic_load_explicit(&g_stop, memory_order_relaxed)) xw_os_relax();
                    continue;
                }
                sa_poll_wait(T, me, -1, ep, gate - margin);
                continue;
            }
            if (now - t_spin < G->spin_ns) { xw_os_relax(); continue; }
            int pe = -1;
            if (ik->role == 0)
                for (int p = 0; p < ek->npred && pe < 0; p++) {
                    const int ne = ep - ek->eoff[p];
                    if (ne >= 0 && atomic_load_explicit(&T->done[ek->pred[p]], memory_order_acquire) < (uint32_t)ne + 1 && ne == ep)
                        pe = ek->pred[p];
                }
            sa_poll_wait(T, me, pe, ep, 0);
        }
        /* run item j (j == k: in order; j > k: slipped ahead of the not-run items in [k, j)) */
        const xw_item *it = &T->list[h][j];
        const int64_t st = xw_os_now_ns();
        if (la_t0 && S->nhold[h] < S->caphold[h]) S->hold[h][S->nhold[h]++] = (xw_hold){ep, ik->entry, la_per, la_t0, st};
        if (j != k && S->nslip[h] < S->capslip[h]) {
            int ns = 0;
            for (int q = k; q < j; q++) ns += !ran[q];
            S->slip[h][S->nslip[h]++] = (xw_slip){ep, it->entry, ik->entry, ns, st};
        }
        if (it->role == 1) {
            const xw_entry_desc *e = &D->ent[it->entry];
            const uint32_t tok = (uint32_t)(ep + 1) * (uint32_t)D->nent + (uint32_t)e->id + 1u;
            team_serve(&T->teams[T->e[it->entry].team], it->wid, tok);
        } else {
            if (j == k && gate && !prewoke) {
                /* in-order gated team entry: the executor's team prewake (gmpc split) is not used in slip mode */
            }
            sa_master(T, me, j, ep, st);
        }
        sa_lock();
        ran[j] = 1;
        while (k < n && ran[k]) k++;
        g_sa_k[h] = k;
        g_sa_busy[h] = 0;
        sa_unlock();
    }
}
static int sa_tab_index(const xw_table *T)
{
    for (int t = 0; t < g_ntab; t++)
        if (g_tabs[t] == T) return t;
    return -1;
}
static void sa_setup(xw_table **tabs, int ntab, const xw_config *cfg)
{
    g_sat = xw_os_calloc((size_t)ntab + 1, sizeof *g_sat);
    for (int t = 0; t < ntab; t++) {
        xw_table *T = tabs[t];
        const xw_table_desc *D = T->d;
        xw_sa_tab *S = &g_sat[t];
        S->per = xw_os_calloc((size_t)D->nnodes + 1, 1);
        int np = 0;
        /* hard periodic nodes: period < hyper_ms, or exactly the nodes named in XW_SLIP_NODES ("ctrl,vad", if set) */
        const char *nl = getenv("XW_SLIP_NODES");
        char names[256] = "";
        for (int i = 0; i < D->nnodes; i++) {
            if (nl && *nl) {
                const size_t ln = strlen(D->nodes[i].name);
                for (const char *q = nl; *q;) {
                    const char *end = strchr(q, ',');
                    if (!end) end = q + strlen(q);
                    if ((size_t)(end - q) == ln && !strncmp(q, D->nodes[i].name, ln)) S->per[i] = 1;
                    q = *end ? end + 1 : end;
                }
            } else S->per[i] = D->hyper_ms > 0 && D->nodes[i].period_ms > 0 && D->nodes[i].period_ms < D->hyper_ms;
            np += S->per[i];
            if (S->per[i] && strlen(names) + strlen(D->nodes[i].name) + 2 < sizeof names) {
                if (*names) strcat(names, ",");
                strcat(names, D->nodes[i].name);
            }
        }
        S->started = xw_os_calloc((size_t)D->nent + 1, sizeof(uint32_t));
        S->committed = xw_os_calloc((size_t)D->nent + 1, sizeof(uint32_t));
        for (int sl = 0; sl < XW_MAXW; sl++) {
            S->ran[sl] = xw_os_calloc((size_t)T->nlist[sl] + 1, 1);
            S->capslip[sl] = T->nlist[sl] * (D->epochs > 0 ? D->epochs : 1);
            S->slip[sl] = xw_os_calloc((size_t)S->capslip[sl] + 1, sizeof(xw_slip));
            S->caphold[sl] = S->capslip[sl];
            S->hold[sl] = xw_os_calloc((size_t)S->caphold[sl] + 1, sizeof(xw_hold));
        }
        printf("SLIPAHEAD table=%s on periodic_nodes=%d (%s%s) poll_us=%lld lookahead=%d\n", D->path, np, names, nl && *nl ? "; XW_SLIP_NODES" : "",
               (long long)(g_sa_poll_ns / 1000), g_sa_la);
    }
    for (int s = 0; s < XW_MAXW; s++) { g_sa_tab[s] = NULL; g_sa_ev[s] = 0; g_sa_k[s] = 0; g_sa_busy[s] = 0; }
    (void)cfg;
}
static void sa_report(const xw_table *T, int t)
{
    const xw_table_desc *D = T->d;
    const xw_sa_tab *S = &g_sat[t];
    long tot = 0;
    for (int h = 0; h < XW_MAXW; h++)
        for (int i = 0; i < S->nslip[h]; i++) {
            const xw_slip *x = &S->slip[h][i];
            const xw_entry_desc *e = &D->ent[x->entry], *q = &D->ent[x->skipped];
            printf("XWSLIP %d,%d,%d,%d,%s,%d,%d,%s,%d,%lld,%lld\n", t, h, x->ep, x->entry, D->nodes[e->node].name, e->inst,
                   x->skipped, D->nodes[q->node].name, x->nskip, (long long)x->t, (long long)T->t0);
            tot++;
        }
    printf("SLIPSUM table=%s lane_slips=%ld\n", D->path, tot);
    if (!g_sa_la) return;
    long nh = 0;
    double hms = 0;
    for (int h = 0; h < XW_MAXW; h++)
        for (int i = 0; i < S->nhold[h]; i++) {
            const xw_hold *x = &S->hold[h][i];
            const xw_entry_desc *e = &D->ent[x->entry];
            printf("XWHOLD %d,%d,%d,%d,%s,%d,%s,%lld,%lld,%lld\n", t, h, x->ep, x->entry, D->nodes[e->node].name, x->per,
                   x->per >= 0 ? D->nodes[D->ent[x->per].node].name : "-", (long long)x->t0, (long long)x->t1, (long long)T->t0);
            nh++;
            hms += (double)(x->t1 - x->t0) / 1e6;
        }
    printf("SLIPHOLD table=%s holds=%ld held_ms=%.3f\n", D->path, nh, hms);
}

static void walk(xw_table *T, xw_walker *me)
{
    if (g_sa) {
        xw_sa_tab *S = &g_sat[sa_tab_index(T)];
        for (int ep = 0; ep < T->d->epochs; ep++) walk_epoch_sa(T, S, me, ep, T->t0 + (int64_t)ep * T->H);
        return;
    }
    for (int ep = 0; ep < T->d->epochs; ep++) walk_epoch(T, me, ep, T->t0 + (int64_t)ep * T->H, -1);
}

/* the mode of epoch g (mode run): latched once, by the first walker to get here, at base(g) - mode_latch_ns at the earliest */
static int mode_latch(int g)
{
    int m = atomic_load_explicit(&g_mode_of[g], memory_order_acquire);
    if (m >= 0) return m;
    const int pm = g ? atomic_load_explicit(&g_mode_of[g - 1], memory_order_acquire) : G->mode0;
    const int64_t base = g ? atomic_load_explicit(&g_mode_base[g - 1], memory_order_acquire) + g_tabs[pm]->H : g_t0_ns;
    atomic_store_explicit(&g_mode_base[g], base, memory_order_release);   /* every latcher stores the same value */
    const int64_t at = base - G->mode_latch_ns;
    if (xw_os_now_ns() < at && !atomic_load_explicit(&g_stop, memory_order_relaxed)) sleep_until(at);
    m = atomic_load_explicit(&g_mode_of[g], memory_order_acquire);
    if (m >= 0) return m;
    int want = G->mode_seq && G->mode_seq[g] >= 0 ? G->mode_seq[g] : atomic_load_explicit(&g_mode_req, memory_order_acquire);
    if (want < 0 || want >= g_ntab) want = pm;
    const int64_t rt = atomic_load_explicit(&g_mode_req_t, memory_order_acquire);
    int exp = -1;
    if (atomic_compare_exchange_strong_explicit(&g_mode_of[g], &exp, want, memory_order_acq_rel, memory_order_acquire)) {
        g_mode_latch[g] = xw_os_now_ns();
        g_mode_reqt[g] = want != pm ? rt : 0;
        /* a switch: the executor may warm the new mode's devices now, mode_latch_ns before the boundary */
        if (want != pm && g_ex->mode_prewarm) g_ex->mode_prewarm(g_ex->ctx, want);
        atomic_store_explicit(&g_mode_last_latch, g + 1, memory_order_release);
        return want;
    }
    return exp;
}

static void walk_modes(xw_walker *me)
{
    for (int g = 0; g < G->mode_epochs; g++) {
        const int m = mode_latch(g);
        walk_epoch(g_tabs[m], me, g, atomic_load_explicit(&g_mode_base[g], memory_order_acquire), m);
    }
}

/* ---- walker threads and the main (watchdog) loop ----------------------------------------------------------------- */
typedef struct { _Atomic uint32_t count, gen; uint32_t n; } xw_barrier;
static void barrier_wait(xw_barrier *b)
{
    const uint32_t g = atomic_load_explicit(&b->gen, memory_order_acquire);
    if (atomic_fetch_add_explicit(&b->count, 1, memory_order_acq_rel) + 1 == b->n) {
        atomic_store_explicit(&b->count, 0, memory_order_relaxed);
        atomic_fetch_add_explicit(&b->gen, 1, memory_order_release);
        xw_os_wake32(&b->gen);
        return;
    }
    while (atomic_load_explicit(&b->gen, memory_order_acquire) == g) xw_os_wait32(&b->gen, g, 0);
}

static uint8_t g_used[XW_MAXW];
static int g_nwalkers, g_ntab;
static xw_table **g_tabs;
static xw_barrier g_bar;
static _Atomic uint32_t g_fin;              /* walkers finished with the current table (wait word of main) */
static _Atomic uint32_t g_t0_word;
static int64_t g_t0_ns;

static int slot_kind(int c) { return g_pf->kind[c >= XW_LANE0 ? c - XW_LANE0 : c]; }

static void walker_body(xw_walker *me) __attribute__((noinline));
static void walker_body(xw_walker *me)
{
    tc = &me->cnt;
    me->solo.nw = 1;
    me->solo.harts[0] = me->hart;
    t_team = &me->solo;
    if (g_ex->thread_init) g_ex->thread_init(g_ex->ctx, &me->solo);
    /* prepare: the first used walker of each CPU kind (a hart's shared walker, else its S8 lane walker) prepares every
     * model for that kind (serialised by the executor) */
    {
        const int kind = g_pf->kind[me->hart];
        int first = -1;
        for (int c = 0; c < XW_MAXW && first < 0; c++)
            if (g_used[c] && (c < XW_NCPUH || c >= XW_LANE0) && slot_kind(c) == kind) first = c;
        if (!g_pf->accel[kind] && first == me->slot && g_ex->prepare) g_ex->prepare(g_ex->ctx, kind);
    }
    barrier_wait(&g_bar);                   /* prepared */
    if (G->fifo > 0) {  /* after preparation: packing weights is long compute with no blocking call (RLIMIT_RTTIME) */
        /* S8: a lane walker runs lane_boost levels above its hart's shared walker */
        const int prio = G->fifo + (me->lane ? G->lane_boost : 0);
        const int rc = xw_os_set_rt_prio_self(prio);
        if (rc) fprintf(stderr, "%s: hart %d: SCHED_FIFO %d refused (%s)\n", G->tag, me->hart, prio, xw_os_strerror(rc));
    }
    const int rounds = G->mode_epochs > 0 ? 1 : g_ntab;   /* a mode run is one round over all mode tables */
    for (int t = 0; t < rounds; t++) {
        barrier_wait(&g_bar);               /* main publishes t0 after this */
        while (atomic_load_explicit(&g_t0_word, memory_order_acquire) != (uint32_t)t + 1)
            xw_os_wait32(&g_t0_word, atomic_load(&g_t0_word), 1000000);
        g_tabs[t]->t0 = g_t0_ns;
        t_last_block = xw_os_now_ns();
        t_breaths = 0;
        const int64_t c0 = xw_os_thread_cpu_ns();
        if (G->mode_epochs > 0) walk_modes(me);
        else walk(g_tabs[t], me);
        me->cnt.cpu_ms = (double)(xw_os_thread_cpu_ns() - c0) / 1e6;
        me->cnt.breaths = t_breaths;
        atomic_fetch_add_explicit(&g_fin, 1, memory_order_seq_cst);
        xw_os_wake32(&g_fin);
    }
}

static void walker_entry(void *arg)
{
    xw_walker *me = arg;
    /* placement first, before any frame with vector spill slots (see the plan interpreter's main_thread, interp/core/mb_interp.c) */
    if (g_pf->accel[g_pf->kind[me->hart]]) {
        const int cpu = g_pf->proxy_cpu[me->hart];
        if (cpu >= 0 && xw_os_pin_self(cpu)) {
            fprintf(stderr, "%s: proxy hart %d: cannot pin to CPU %d\n", G->tag, me->hart, cpu);
            xw_os_abort(4);
        }
    } else if (G->inline_single) {
        /* Spike + pk: the calling thread, no placement */
    } else if (g_pf->place ? g_pf->place(me->hart) : xw_os_pin_self(g_pf->cpu_of_hart[me->hart])) {
        fprintf(stderr, "%s: hart %d could not be placed\n", G->tag, me->hart);
        xw_os_abort(4);
    }
    me->ok = 1;
    walker_body(me);
}

/* Q566: per-node shed classes and shed counts of a drained table (records of every epoch, warm-up included) */
static void shed_report(const xw_table *T, const xw_config *cfg)
{
    if (!cfg->shed) return;
    const xw_table_desc *D = T->d;
    for (int i = 0; i < D->nnodes; i++) {
        uint64_t n[4] = {0};
        for (int h = 0; h < XW_MAXW; h++)
            for (int r = 0; r < T->nrec[h]; r++) {
                const xw_rec *x = &T->rec[h][r];
                if (D->ent[x->entry].node == i && x->status >= 0 && x->status <= 3) n[x->status]++;
            }
        const uint64_t np = atomic_exchange_explicit(&((xw_table *)T)->nprot[i], 0, memory_order_relaxed);
        printf("SHED table=%s node=%s class=%d shed_jobs=%llu shed_protect=%llu skipped_entries=%llu run_entries=%llu\n",
               D->path, D->nodes[i].name, T->ncls[i], (unsigned long long)n[2], (unsigned long long)np,
               (unsigned long long)n[1], (unsigned long long)n[0]);
    }
}

void xw_trace_print(const xw_table *T, int t)
{
    const xw_table_desc *D = T->d;
    for (int h = 0; h < XW_MAXW; h++)
        for (int r = 0; r < T->nrec[h]; r++) {
            const xw_rec *x = &T->rec[h][r];
            const xw_entry_desc *e = &D->ent[x->entry];
            printf("XWREC %d,%d,%d,%s,%d,%d,%d,%lld,%lld,%d,%d,%lld\n", t, x->entry, x->epoch, D->nodes[e->node].name,
                   e->inst, e->group, e->job, (long long)x->st, (long long)x->en, x->cpu, x->status, (long long)T->t0);
        }
}

int xw_run(xw_table **tabs, int ntab, const xw_exec *ex, const xw_platform *pf, const xw_config *cfg,
           const xw_hooks *hooks)
{
    G = cfg;
    g_ex = ex;
    g_pf = pf;
    g_tabs = tabs;
    g_ntab = ntab;
    memset(g_used, 0, sizeof g_used);
    /* walkers: every CPU of any table entry (lane nodes excepted), plus every lane list of any table */
    for (int t = 0; t < ntab; t++) {
        const xw_table_desc *D = tabs[t]->d;
        for (int e = 0; e < D->nent; e++)
            for (int c = 0; c < D->ent[e].ncpu; c++)
                if (!D->nodes[D->ent[e].node].lane) g_used[D->ent[e].cpus[c]] = 1;
        for (int sl = XW_LANE0; sl < XW_MAXW; sl++)
            if (tabs[t]->nlist[sl] > 0) g_used[sl] = 1;
    }
    if (hooks && hooks->adjust_used) hooks->adjust_used(hooks->ctx, g_used);
    g_nwalkers = 0;
    for (int c = 0; c < XW_MAXW; c++) g_nwalkers += g_used[c];
    if (!g_nwalkers) { fprintf(stderr, "%s: no harts\n", cfg->tag); return 2; }
    if (cfg->inline_single && g_nwalkers != 1) {
        fprintf(stderr, "%s: this build runs one walker on the calling thread; the tables use %d\n", cfg->tag,
                g_nwalkers);
        return 2;
    }
    g_sa = 0;
#ifndef __ZEPHYR__
    if (getenv("XW_SLIP_AHEAD") && atoi(getenv("XW_SLIP_AHEAD")) > 0) {   /* hw-suite H26 (c): opt-in slip-ahead */
        if (cfg->shed || cfg->mode_epochs > 0 || cfg->inline_single)
            fprintf(stderr, "%s: XW_SLIP_AHEAD ignored (shedding, mode run or inline walker)\n", cfg->tag);
        else {
            g_sa = 1;
            if (getenv("XW_SLIP_POLL_US") && atoi(getenv("XW_SLIP_POLL_US")) > 0) g_sa_poll_ns = 1000LL * atoi(getenv("XW_SLIP_POLL_US"));
            g_sa_la = getenv("XW_SLIP_LOOKAHEAD") && atoi(getenv("XW_SLIP_LOOKAHEAD")) > 0;
            sa_setup(tabs, ntab, cfg);
        }
    }
#endif
    atomic_store(&g_stop, 0);
    atomic_store(&g_fin, 0);
    atomic_store(&g_t0_word, 0);
    memset(&g_bar, 0, sizeof g_bar);
    g_bar.n = (uint32_t)g_nwalkers + (cfg->inline_single ? 0 : 1);
    memset(g_w, 0, sizeof g_w);
    for (int c = 0; c < XW_MAXW; c++) {
        if (!g_used[c]) continue;
        g_w[c].hart = c >= XW_LANE0 ? c - XW_LANE0 : c;
        g_w[c].slot = c;
        g_w[c].lane = c >= XW_LANE0;
    }
    if (cfg->inline_single) {
        /* one walker on this thread: the main loop's work happens around it */
        int c = 0;
        while (!g_used[c]) c++;
        xw_walker *me = &g_w[c];
        tc = &me->cnt;
        me->solo.nw = 1;
        me->solo.harts[0] = me->hart;
        t_team = &me->solo;
        if (ex->thread_init) ex->thread_init(ex->ctx, &me->solo);
        if (!pf->accel[pf->kind[me->hart]] && ex->prepare) ex->prepare(ex->ctx, pf->kind[me->hart]);
        if (ex->after_prepare && ex->after_prepare(ex->ctx)) return 2;
    } else {
        for (int c = 0; c < XW_MAXW; c++) {
            if (!g_used[c]) continue;
            const int hart = g_w[c].hart;
            const int cpu = pf->accel[pf->kind[hart]] ? pf->proxy_cpu[hart] : pf->cpu_of_hart[hart];
            if (xw_os_thread_start(&g_w[c].th, walker_entry, &g_w[c], cfg->stack_bytes, cpu, c)) {
                fprintf(stderr, "%s: cannot start walker %d\n", cfg->tag, c);
                return 4;
            }
        }
        barrier_wait(&g_bar);               /* every model prepared */
        if (cfg->fifo > 0) xw_os_set_rt_prio_self(cfg->fifo + 10 > 99 ? 99 : cfg->fifo + 10);  /* watchdog above */
        if (ex->after_prepare && ex->after_prepare(ex->ctx)) xw_os_abort(2);
    }
    if (cfg->mode_epochs > 0 && !cfg->inline_single) {   /* vq-integ: one mode run over all tables */
        const int E = cfg->mode_epochs;
        g_mode_of = xw_os_calloc((size_t)E + 1, sizeof(*g_mode_of));
        g_mode_base = xw_os_calloc((size_t)E + 1, sizeof(*g_mode_base));
        g_mode_latch = xw_os_calloc((size_t)E + 1, sizeof(int64_t));
        g_mode_reqt = xw_os_calloc((size_t)E + 1, sizeof(int64_t));
        for (int g = 0; g <= E; g++) atomic_store(&g_mode_of[g], -1);
        atomic_store(&g_mode_req, cfg->mode0);
        atomic_store(&g_mode_req_t, 0);
        atomic_store(&g_mode_last_latch, 0);
        for (int t = 0; t < ntab; t++) {
            xw_table *T = tabs[t];
            const xw_table_desc *D = T->d;
            if (T->H <= 0) { fprintf(stderr, "%s: mode table %s has no hyper period\n", cfg->tag, D->path); xw_os_abort(2); }
            for (int e = 0; e < D->nent; e++) {
                const xw_entry_desc *x = &D->ent[e];
                if (x->u0 > 0 && ex->cut_unsafe && ex->cut_unsafe(ex->ctx, T->e[e].model, x->u0)) {
                    fprintf(stderr, "%s: table %s entry %d starts at unsafe cut %d\n", cfg->tag, D->path, e, x->u0);
                    xw_os_abort(2);
                }
            }
            for (int h = 0; h < XW_MAXW; h++) T->nrec[h] = 0;
        }
        atomic_store(&g_mode_run, 1);
        barrier_wait(&g_bar);
        g_t0_ns = xw_os_now_ns() + cfg->t0_lead_ns;
        for (int t = 0; t < ntab; t++) tabs[t]->t0 = g_t0_ns;
        atomic_store_explicit(&g_t0_word, 1u, memory_order_seq_cst);
        xw_os_wake32(&g_t0_word);
        /* measured window: base(mode_warm) .. base(E - 1) + H(mode(E - 1)), known once those epochs are latched */
        const int wg = cfg->mode_warm < E ? cfg->mode_warm : E - 1;
        int64_t wend = 0, stop_at = 0;
        int wstate = 0;
        for (;;) {
            const uint32_t f = atomic_load_explicit(&g_fin, memory_order_seq_cst);
            if (f == (uint32_t)g_nwalkers) break;
            const int64_t now = xw_os_now_ns();
            const int64_t nl = atomic_load_explicit(&g_mode_last_latch, memory_order_acquire);
            if (wstate == 0 && nl > wg && now >= atomic_load(&g_mode_base[wg])) {
                if (hooks && hooks->window) hooks->window(hooks->ctx, 0, 0);
                wstate = 1;
            }
            if (wstate == 1 && nl >= E) {
                const int lm = atomic_load(&g_mode_of[E - 1]);
                wend = atomic_load(&g_mode_base[E - 1]) + tabs[lm]->H;
                stop_at = wend + (int64_t)(cfg->grace_s * 1e9);
                wstate = 2;
            }
            if (wstate == 2 && now >= wend) {
                if (hooks && hooks->window) hooks->window(hooks->ctx, 0, 1);
                wstate = 3;
            }
            if (stop_at && now >= stop_at && !atomic_load(&g_stop)) atomic_store(&g_stop, 1);
            if (stop_at && now >= stop_at + cfg->kill_after_ns) {
                fprintf(stderr, "%s: WATCHDOG: mode run not drained 10 s after stop (%u/%d walkers done)\n", cfg->tag, f, g_nwalkers);
                fflush(stdout);
                xw_os_abort(3);
            }
            xw_os_wait32(&g_fin, f, 1000000);   /* 1 ms: the window edges need the main loop awake */
        }
        if (wstate < 3 && hooks && hooks->window) { if (wstate == 0) hooks->window(hooks->ctx, 0, 0); hooks->window(hooks->ctx, 0, 1); }
        atomic_store(&g_mode_run, 0);
        const int stopped = atomic_load(&g_stop);
        atomic_store(&g_stop, 0);
        int nsw = 0;
        for (int g = 0; g < E; g++) {
            const int m = atomic_load(&g_mode_of[g]);
            const int pm = g ? atomic_load(&g_mode_of[g - 1]) : cfg->mode0;
            if (m != pm) nsw++;
            printf("MODEEP %d mode=%d base_ns=%lld latch_ns=%lld req_ns=%lld\n", g, m, (long long)atomic_load(&g_mode_base[g]),
                   (long long)g_mode_latch[g], (long long)g_mode_reqt[g]);
        }
        printf("RESULT modes tables=%d epochs=%d warm=%d switches=%d t0_ns=%lld end_ns=%lld stop_raised=%d\n", ntab, E, cfg->mode_warm, nsw,
               (long long)g_t0_ns, (long long)wend, stopped);
        for (int t = 0; t < ntab; t++) {
            xw_table *T = tabs[t];
            const xw_table_desc *D = T->d;
            if (hooks && hooks->table_done) hooks->table_done(hooks->ctx, t, T);
            uint64_t nrun = 0, nskip = 0, ndrop = 0, nstop = 0;
            for (int h = 0; h < XW_MAXW; h++)
                for (int r = 0; r < T->nrec[h]; r++) {
                    const int st = T->rec[h][r].status;
                    nrun += st == 0; nskip += st == 1; ndrop += st == 2; nstop += st == 3;
                }
            printf("RESULT mm table=%s entries=%d epochs=%d hyper_ms=%.3f records_run=%llu skipped=%llu dropped_jobs=%llu "
                   "stopped=%llu stop_raised=%d shed=%d fifo=%d\n", D->path, D->nent, E, D->hyper_ms,
                   (unsigned long long)nrun, (unsigned long long)nskip, (unsigned long long)ndrop,
                   (unsigned long long)nstop, stopped, cfg->shed, cfg->fifo);
            shed_report(T, cfg);
        }
        if (ex->table_report) ex->table_report(ex->ctx);
        for (int h = 0; h < XW_MAXW; h++) {
            if (!g_used[h]) continue;
            const xw_cnt *c = &g_w[h].cnt;
            printf("MMSTAT hart=%d lane=%d spins_ok=%llu futex_waits=%llu wakes=%llu safety_timeouts=%llu "
                   "lost_wake_suspects=%llu forks=%llu fork_sleeps=%llu breaths=%llu cpu_ms=%.1f\n", g_w[h].hart,
                   g_w[h].lane, (unsigned long long)c->spins_ok, (unsigned long long)c->futex_waits,
                   (unsigned long long)c->wakes, (unsigned long long)c->safety_to, (unsigned long long)c->lost_suspect,
                   (unsigned long long)c->forks, (unsigned long long)c->fork_sleeps, (unsigned long long)c->breaths,
                   c->cpu_ms);
        }
        for (int c = 0; c < XW_MAXW; c++)
            if (g_used[c]) xw_os_thread_join(&g_w[c].th);
        return 0;
    }
    for (int t = 0; t < ntab; t++) {
        xw_table *T = tabs[t];
        const xw_table_desc *D = T->d;
        for (int e = 0; e < D->nent; e++) {
            const xw_entry_desc *x = &D->ent[e];
            if (x->u0 > 0 && ex->cut_unsafe && ex->cut_unsafe(ex->ctx, T->e[e].model, x->u0)) {
                fprintf(stderr, "%s: table %s entry %d starts at unsafe cut %d\n", cfg->tag, D->path, e, x->u0);
                if (cfg->inline_single) return 2;
                xw_os_abort(2);
            }
        }
        for (int h = 0; h < XW_MAXW; h++) T->nrec[h] = 0;
        const int64_t H = T->H;
        if (cfg->inline_single) {
            xw_walker *me = NULL;
            for (int c = 0; c < XW_MAXW && !me; c++)
                if (g_used[c]) me = &g_w[c];
            g_t0_ns = xw_os_now_ns() + cfg->t0_lead_ns;
            T->t0 = g_t0_ns;
            /* the measured window and stop: no concurrent main loop; dur_s stops at the next entry past t0 + dur */
            t_last_block = xw_os_now_ns();
            t_breaths = 0;
            const int64_t c0 = xw_os_thread_cpu_ns();
            walk(T, me);
            me->cnt.cpu_ms = (double)(xw_os_thread_cpu_ns() - c0) / 1e6;
            me->cnt.breaths = t_breaths;
        } else {
            barrier_wait(&g_bar);
            g_t0_ns = xw_os_now_ns() + cfg->t0_lead_ns;
            atomic_store_explicit(&g_t0_word, (uint32_t)t + 1, memory_order_seq_cst);
            xw_os_wake32(&g_t0_word);
            const int64_t wstart = g_t0_ns + (int64_t)D->warm * H, wend = g_t0_ns + (int64_t)D->epochs * H;
            if (H > 0) {               /* vq-integ: the window sleeps end early when a stop was requested (xw_stop_request) */
                sleep_until_or_stop(wstart);
                if (hooks && hooks->window) hooks->window(hooks->ctx, t, 0);
                sleep_until_or_stop(wend);
                if (hooks && hooks->window) hooks->window(hooks->ctx, t, 1);
            }
            /* watchdog: raise stop at the duration (corun tables) or at the end + grace; abort if the drain does not
             * finish within kill_after of that (a hang must not keep FIFO threads on the cores) */
            const int64_t stop_at = D->dur_s > 0 ? g_t0_ns + (int64_t)(D->dur_s * 1e9)
                                                 : (H > 0 ? wend + (int64_t)(cfg->grace_s * 1e9) : 0);
            const int64_t kill_at = stop_at ? stop_at + cfg->kill_after_ns : 0;
            for (;;) {
                const uint32_t f = atomic_load_explicit(&g_fin, memory_order_seq_cst);
                if (f == (uint32_t)g_nwalkers) break;
                const int64_t now = xw_os_now_ns();
                if (stop_at && now >= stop_at && !atomic_load(&g_stop)) atomic_store(&g_stop, 1);
                if (kill_at && now >= kill_at) {
                    fprintf(stderr, "%s: WATCHDOG: table %s not drained 10 s after stop (%u/%d walkers done)\n", cfg->tag,
                            D->path, f, g_nwalkers);
                    fflush(stdout);
                    xw_os_abort(3);
                }
                xw_os_wait32(&g_fin, f, 100000000);
            }
            atomic_store(&g_fin, 0);
        }
        const int stopped = atomic_load(&g_stop);
        atomic_store(&g_stop, 0);
        if (hooks && hooks->table_done) hooks->table_done(hooks->ctx, t, T);
        uint64_t nrun = 0, nskip = 0, ndrop = 0, nstop = 0;
        for (int h = 0; h < XW_MAXW; h++)
            for (int r = 0; r < T->nrec[h]; r++) {
                const int s = T->rec[h][r].status;
                nrun += s == 0; nskip += s == 1; ndrop += s == 2; nstop += s == 3;
            }
        printf("RESULT mm table=%s entries=%d epochs=%d hyper_ms=%.3f records_run=%llu skipped=%llu dropped_jobs=%llu "
               "stopped=%llu stop_raised=%d shed=%d fifo=%d\n", D->path, D->nent, D->epochs, D->hyper_ms,
               (unsigned long long)nrun, (unsigned long long)nskip, (unsigned long long)ndrop,
               (unsigned long long)nstop, stopped, cfg->shed, cfg->fifo);
        shed_report(T, cfg);
        if (g_sa) sa_report(T, t);
        if (ex->table_report) ex->table_report(ex->ctx);
        for (int h = 0; h < XW_MAXW; h++) {
            if (!g_used[h]) continue;
            const xw_cnt *c = &g_w[h].cnt;
            printf("MMSTAT hart=%d lane=%d spins_ok=%llu futex_waits=%llu wakes=%llu safety_timeouts=%llu "
                   "lost_wake_suspects=%llu forks=%llu fork_sleeps=%llu breaths=%llu cpu_ms=%.1f\n", g_w[h].hart,
                   g_w[h].lane, (unsigned long long)c->spins_ok, (unsigned long long)c->futex_waits,
                   (unsigned long long)c->wakes, (unsigned long long)c->safety_to, (unsigned long long)c->lost_suspect,
                   (unsigned long long)c->forks, (unsigned long long)c->fork_sleeps, (unsigned long long)c->breaths,
                   c->cpu_ms);
            memset(&g_w[h].cnt, 0, sizeof g_w[h].cnt);
        }
    }
    if (!cfg->inline_single)
        for (int c = 0; c < XW_MAXW; c++)
            if (g_used[c]) xw_os_thread_join(&g_w[c].th);
    return 0;
}
