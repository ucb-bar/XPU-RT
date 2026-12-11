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
    c->event_deadline_ns = 5000000000LL;   /* events: 5 s per command (DESIGN.md "Events") */
    c->watch_poll_ns = 100000000;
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
    /* lost_suspect split (C635): late = the publisher had stamped the entry but not yet sent its wakes when the
     * safety timeout fired (a delayed wake); sent = the wakes had been sent before the timeout and this walker still
     * slept through to the timeout (a lost wake at the OS layer) */
    uint64_t lost_late, lost_sent, lost_sent_edge;   /* sent: wakes sent >= safety / 2 before the timeout fired;
                                                        sent_edge: within safety / 2 of it (the wake and the timeout
                                                        crossed: a race at the timeout, not a lost wake) */
    int64_t lost_sent_max_ns;                       /* longest time a sent wake went unanswered before the timeout */
    int64_t lost_edge_max_ns;                       /* the same for sent_edge (< safety / 2) */
    /* deadline test (C635 gate 4): the waiter's timeout cannot fire before tp + safety (tp = just before it parked;
     * Zephyr rounds timeouts up), and a wake broadcast while it is parked returns 0, not a timeout. So for a timeout
     * with the wakes sent: cross = the wakes started at or after tp + safety (the timeout fired first: not lost);
     * pre = the wakes had all been sent before tp + safety (a lost wake); straddle = the wake loop spans tp + safety */
    uint64_t dl_cross, dl_pre, dl_straddle;
    int64_t dl_pre_max_ns, dl_cross_min_ns;         /* pre: max (tp + safety - wsent); cross: min (wbeg - tp - safety) */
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
static const xw_hooks *g_hk;               /* the run's hooks (request-driven tables: epoch_gate / entry_done) */
static inline void hk_blocked(int d) { if (g_hk && g_hk->blocked) g_hk->blocked(g_hk->ctx, d); }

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
        if (G->team_spin_only || xw_os_now_ns() - t0 < G->team_spin_ns) { xw_os_relax(); continue; }
        atomic_store_explicit(&T->msleep, 1, memory_order_seq_cst);
        d = atomic_load_explicit(&T->ndone, memory_order_seq_cst);
        if (d != need) { hk_blocked(1); fx_wait(&T->ndone, d, G->safety_ns); hk_blocked(-1); tc->fork_sleeps++; }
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
                if (G->team_spin_only || xw_os_now_ns() - t0 < G->team_spin_ns) { xw_os_relax(); continue; }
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
            if (l != need) { hk_blocked(1); fx_wait(&T->left, l, G->safety_ns); hk_blocked(-1); tc->futex_waits++; }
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

static int name_in_list(const char *list, const char *name)
{   /* "A,B,..." contains name */
    const size_t n = strlen(name);
    for (const char *q = list; q && *q;) {
        const char *end = strchr(q, ',');
        if (!end) end = q + strlen(q);
        if ((size_t)(end - q) == n && !strncmp(q, name, n)) return 1;
        q = *end ? end + 1 : end;
    }
    return 0;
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
    T->nfail = xw_os_calloc((size_t)d->nnodes + 1, sizeof(uint32_t));
    T->evt = xw_os_calloc((size_t)d->nnodes + 1, 1);
    for (int i = 0; i < d->nnodes; i++)        /* events: --event NODE,... or the executor (models file / model kind) */
        T->evt[i] = name_in_list(cfg->event_nodes, d->nodes[i].name) ||
                    (ex->is_event && ex->is_event(ex->ctx, T->node_model[i], d->nodes[i].name));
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
        r->rel_ns = (int64_t)(e->rel_ms * 1e6);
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
    T->wsent = xw_os_calloc((size_t)d->nent + 1, sizeof(uint32_t));
    T->wsent_ns = xw_os_calloc((size_t)d->nent + 1, sizeof(int64_t));
    T->wbeg_ns = xw_os_calloc((size_t)d->nent + 1, sizeof(int64_t));
    T->H = (int64_t)(d->hyper_ms * 1e6);
    shed_bind(T, ex, cfg);
    return T;
}

/* ---- done stamps and wakes --------------------------------------------------------------------------------------- */
static void publish(xw_table *T, int e, uint32_t v)
{
    atomic_store_explicit(&T->done[e], v, memory_order_seq_cst);
    uint64_t m = atomic_load_explicit(&T->wmask[e], memory_order_seq_cst);
    atomic_store_explicit(&T->wbeg_ns[e], xw_os_now_ns(), memory_order_relaxed);
    while (m) {
        const int h = __builtin_ctzll(m);
        m &= m - 1;
        atomic_fetch_add_explicit(&g_w[h].wword, 1, memory_order_seq_cst);
        xw_os_wake32(&g_w[h].wword);
        tc->wakes++;
    }
    atomic_store_explicit(&T->wsent_ns[e], xw_os_now_ns(), memory_order_relaxed);
    atomic_store_explicit(&T->wsent[e], v, memory_order_seq_cst);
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
        const int64_t tp = xw_os_now_ns();
        if (fx_wait(&me->wword, w, G->safety_ns) < 0) {
            me->cnt.safety_to++;
            /* read wsent before done: wsent >= need implies done >= need, so "sent" is never over-counted */
            const uint32_t ws = atomic_load_explicit(&T->wsent[e], memory_order_seq_cst);
            const int64_t wns = atomic_load_explicit(&T->wsent_ns[e], memory_order_relaxed), tto = xw_os_now_ns();
            const int64_t wbg = atomic_load_explicit(&T->wbeg_ns[e], memory_order_relaxed), dl = tp + G->safety_ns;
            if (atomic_load_explicit(&T->done[e], memory_order_seq_cst) >= need) {
                me->cnt.lost_suspect++;
                if (ws < need) me->cnt.lost_late++;
                else if (ws == need && tto - wns >= G->safety_ns / 2) {
                    me->cnt.lost_sent++;
                    if (tto - wns > me->cnt.lost_sent_max_ns) me->cnt.lost_sent_max_ns = tto - wns;
                } else {
                    me->cnt.lost_sent_edge++;
                    if (ws == need && tto - wns > me->cnt.lost_edge_max_ns) me->cnt.lost_edge_max_ns = tto - wns;
                }
                if (ws == need) {
                    if (wbg >= dl) {
                        if (!me->cnt.dl_cross || wbg - dl < me->cnt.dl_cross_min_ns) me->cnt.dl_cross_min_ns = wbg - dl;
                        me->cnt.dl_cross++;
                    } else if (wns < dl) {
                        me->cnt.dl_pre++;
                        if (dl - wns > me->cnt.dl_pre_max_ns) me->cnt.dl_pre_max_ns = dl - wns;
                    } else
                        me->cnt.dl_straddle++;
                }
            }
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
int xw_stopping(void) { return atomic_load_explicit(&g_stop, memory_order_relaxed); }
static inline int64_t walk_now(void) { return g_hk && g_hk->now ? g_hk->now(g_hk->ctx) : xw_os_now_ns(); }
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
/* events: per walker slot, event entries set aside past the end of their table (FIFO; DESIGN.md "Events") */
#define XW_MAXPEND 256
typedef struct { xw_table *T; int ep, tix, k; int64_t base; } xw_carry;
static xw_carry g_carry[XW_MAXW][XW_MAXPEND];
static int g_ncarry[XW_MAXW];
static int carried_by(int h, const xw_table *T, int entry)
{
    for (int i = 0; i < g_ncarry[h]; i++)
        if (g_carry[h][i].T == T && T->list[h][g_carry[h][i].k].entry == entry) return 1;
    return 0;
}

/* events: mark a failed event job (status 4): its job is dropped, the table's later event work of this epoch fails too
 * (one command per event table epoch), the executor's hook hears of the command's first failure */
static void event_fail_mark(xw_table *T, const xw_entry_desc *e, int ep)
{
    const uint32_t v = (uint32_t)ep + 1;
    if (atomic_exchange_explicit(&T->drop[e->job], v, memory_order_acq_rel) != v)
        atomic_fetch_add_explicit(&T->nfail[e->node], 1, memory_order_relaxed);
    if (atomic_exchange_explicit(&T->evfail, v, memory_order_acq_rel) != v && g_ex->event_failed)
        g_ex->event_failed(g_ex->ctx, T->e[e->id].model, e->node, e->inst, ep);
}

static void run_item(xw_table *T, xw_walker *me, int ep, int64_t base, int tix, const xw_item *it, int deferred)
{   /* deferred: the protect rule's latest start (prot) belongs to the entry's planned list position, which a deferred
     * entry has left; it runs only in a gap that ends before the next gate instead (walk_epoch) */
    const xw_table_desc *D = T->d;
    const int64_t H = T->H;
    const int64_t margin = G->gate_margin_ns > xw_os_sleep_slack_ns() ? G->gate_margin_ns : xw_os_sleep_slack_ns();
    const uint32_t v = (uint32_t)ep + 1;
    {
        const xw_entry_desc *e = &D->ent[it->entry];
        const xw_entry_rt *r = &T->e[it->entry];
        xw_team *tm = r->team >= 0 ? &T->teams[r->team] : NULL;
        const uint32_t tok = (uint32_t)(ep + 1) * (uint32_t)D->nent + (uint32_t)e->id + 1u;
        if (tix >= 0 && ep > 0) {          /* mode run, first epoch after a switch: a model's jobs of the previous mode's
                                               table (epoch ep - 1) finish before this table runs the same model (one
                                               context / state per model; instance order across the switch) */
            const int pm = atomic_load_explicit(&g_mode_of[ep - 1], memory_order_acquire);
            if (pm != tix) {
                xw_table *A = g_tabs[pm];
                for (int q = 0; q < A->d->nent; q++)
                    if (A->e[q].model == r->model && !carried_by(me->slot, A, q)) wait_done(A, me, q, (uint32_t)ep);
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
        const int evt = T->evt[e->node];
        if (G->shed && H > 0 && e->root && T->ncls[e->node] > 0 && !evt &&
            atomic_load_explicit(&T->drop[e->job], memory_order_acquire) != v) {
            const int64_t now = xw_os_now_ns(), t = now > base + r->start_ns ? now : base + r->start_ns;
            why = t + r->rem_ns > base + r->dl_ns ? 1 : (!deferred && r->prot_ns != INT64_MAX && t + r->dur_ns > base + r->prot_ns ? 2 : 0);
        }
        if (g_hk && g_hk->entry_gate) {     /* virtual time (k3-forest-sim periodic serve): the hook gates every entry */
            if (!g_hk->entry_gate(g_hk->ctx, T, e->id, ep, e->root && H > 0 ? base + r->start_ns : -1)) status = 3;
        } else if (e->root && H > 0 && !why && !atomic_load_explicit(&g_stop, memory_order_relaxed)) {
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
        const int64_t st = walk_now();
        if (status || atomic_load_explicit(&g_stop, memory_order_relaxed)) status = 3;
        else if (atomic_load_explicit(&T->drop[e->job], memory_order_acquire) == v) status = 1;
        else if (G->shed && H > 0 && evt) {
            /* events (DESIGN.md "Events"): never shed; a failed command fails its later event work; the per-command
             * deadline (base + rel + event_deadline) expired, or a team event (not deferrable) would push a later
             * lower-class entry of its list past its latest start: explicit failure (status 4) */
            if (atomic_load_explicit(&T->evfail, memory_order_acquire) == v ||
                st > base + r->rel_ns + G->event_deadline_ns ||
                (tm && !deferred && r->prot_ns != INT64_MAX && st + r->dur_ns > base + r->prot_ns)) status = 4;
        }
        else if (G->shed && H > 0) {
            /* Q566 priority shedding: a sheddable job (class >= 1) whose remaining work would miss its deadline, or
             * whose entry would push a later lower-class entry of this list past its latest start (prot); a protected
             * job (class 0) only once its deadline has passed (a stale output) */
            const int cls = T->ncls[e->node];
            if (!why) why = (cls > 0 ? st + r->rem_ns > base + r->dl_ns : st > base + r->dl_ns) ? 1
                          : (cls > 0 && !deferred && r->prot_ns != INT64_MAX && st + r->dur_ns > base + r->prot_ns ? 2 : 0);
            if (why) {
                status = 2;
                if (why == 2) atomic_fetch_add_explicit(&T->nprot[e->node], 1, memory_order_relaxed);
                atomic_store_explicit(&T->drop[e->job], v, memory_order_release);
            }
        }
        if (status == 4) event_fail_mark(T, e, ep);
        if (status) {
            if (tm && opened) {
                t_team = &me->solo;
                team_close(tm, tok);
            } else if (tm) team_open(tm, tok, 1);
            const int64_t en = walk_now();
            if (g_hk && g_hk->entry_done) g_hk->entry_done(g_hk->ctx, T, e->id, ep, st, en, status);
            publish(T, e->id, v);
            record(T, me, e->id, ep, st, en, status);
            return;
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
        const int64_t en = walk_now();
        if (g_hk && g_hk->entry_done) g_hk->entry_done(g_hk->ctx, T, e->id, ep, st, en, 0);
        publish(T, e->id, v);
        record(T, me, e->id, ep, st, en, 0);
    }
}

/* deferral (cfg->defer, with shed): set aside a non-team entry instead of holding the list when it is sheddable
 * (class >= 1) or event work and its same-epoch dependency is not done; event work also when running it now would push a
 * later lower-class entry past its latest start (it waits for a slot instead of being shed) */
static int defer_wanted(xw_table *T, int ep, int64_t base, const xw_item *it)
{
    const xw_entry_desc *e = &T->d->ent[it->entry];
    const xw_entry_rt *r = &T->e[it->entry];
    const int evt = T->evt[e->node];
    if (!G->defer || !G->shed || T->H <= 0 || r->team >= 0 || (T->ncls[e->node] < 1 && !evt)) return 0;
    if (evt && atomic_load_explicit(&T->evfail, memory_order_acquire) == (uint32_t)ep + 1) return 0;   /* fails now */
    for (int p = 0; p < e->npred; p++)
        if (e->eoff[p] == 0 && atomic_load_explicit(&T->done[e->pred[p]], memory_order_acquire) < (uint32_t)ep + 1) return 1;
    return evt && r->prot_ns != INT64_MAX && xw_os_now_ns() + r->dur_ns > base + r->prot_ns;
}

static int deps_done(xw_table *T, int ep, int tix, int entry)
{
    const xw_entry_desc *e = &T->d->ent[entry];
    for (int p = 0; p < e->npred; p++) {
        const int ne = ep - e->eoff[p];
        if (ne < 0 || (tix >= 0 && e->eoff[p] && atomic_load_explicit(&g_mode_of[ne], memory_order_acquire) != tix)) continue;
        if (atomic_load_explicit(&T->done[e->pred[p]], memory_order_acquire) < (uint32_t)ne + 1) return 0;
    }
    return 1;
}

/* whisper-npu: event work whose same-epoch dependency on another list is not done waits for it here (holds the list, as
 * without deferral) while it can still end before the next item of this lane is planned to start (the table end for the
 * last item); then it is set aside as before. Set aside right away, such an entry runs only in a gap before a later
 * non-team item's gate, and a lane whose later items are all team roles never offers one: the decode of the NPU-encoder
 * ASR on A78C 3 (later items: split-MPC team roles) was carried until its event deadline (board l01). Returns 1 when the
 * dependencies are done in time (run it now), 0 to set it aside. */
static int defer_hold(xw_table *T, int ep, int64_t base, int tix, int h, int k)
{
    const xw_entry_desc *e = &T->d->ent[T->list[h][k].entry];
    const xw_entry_rt *r = &T->e[T->list[h][k].entry];
    if (!T->evt[e->node] || r->team >= 0) return 0;
    int depwait = 0;
    for (int p = 0; p < e->npred; p++)
        if (e->eoff[p] == 0 && atomic_load_explicit(&T->done[e->pred[p]], memory_order_acquire) < (uint32_t)ep + 1) depwait = 1;
    if (!depwait) return 0;                     /* the push case: set aside as before */
    const int64_t nx = k + 1 < T->nlist[h] ? T->e[T->list[h][k + 1].entry].start_ns : T->H;
    const int64_t latest = base + nx - r->dur_ns;
    while (xw_os_now_ns() < latest) {
        if (deps_done(T, ep, tix, T->list[h][k].entry)) return 1;
        xw_os_sleep_ns(50000);
    }
    return deps_done(T, ep, tix, T->list[h][k].entry) && xw_os_now_ns() <= latest;
}

/* a set-aside entry that will not run: event work past its deadline fails (status 4), else it is shed (status 2);
 * later entries of a dropped job are skipped (status 1). No dependency wait. */
static void drop_item(xw_table *T, xw_walker *me, int ep, const xw_item *it, int fail)
{
    const xw_entry_desc *e = &T->d->ent[it->entry];
    const uint32_t v = (uint32_t)ep + 1;
    const int64_t st = xw_os_now_ns();
    int status = atomic_load_explicit(&T->drop[e->job], memory_order_acquire) == v ? 1 : (fail ? 4 : 2);
    if (status == 4) event_fail_mark(T, e, ep);
    else if (status == 2) atomic_store_explicit(&T->drop[e->job], v, memory_order_release);
    publish(T, e->id, v);
    record(T, me, e->id, ep, st, xw_os_now_ns(), status);
}

static int ev_expired(const xw_table *T, int ep, int64_t base, int entry)
{
    const xw_entry_desc *e = &T->d->ent[entry];
    return T->evt[e->node] && (xw_os_now_ns() > base + T->e[entry].rel_ns + G->event_deadline_ns ||
                                atomic_load_explicit(&((xw_table *)T)->evfail, memory_order_acquire) == (uint32_t)ep + 1);
}

/* is this set-aside entry the continuation of a job that already ran a group (its arena holds the job's state)? */
static int in_progress(const xw_table *T, int ep, int entry)
{
    const xw_entry_desc *e = &T->d->ent[entry];
    return e->group > 0 && e->npred > 0 && e->eoff[0] == 0 &&
           atomic_load_explicit(&((xw_table *)T)->done[e->pred[0]], memory_order_acquire) >= (uint32_t)ep + 1;
}

/* run the set-aside entries (carried from earlier tables first, then this epoch's) that are ready and end before
 * `until`; model >= 0: instead, run (blocking) every set-aside entry of that model whose job is in progress, so that
 * another job of the model never starts inside it. Expired event work fails. */
static void run_aside(xw_table *T, xw_walker *me, int ep, int64_t base, int tix, int *pend, int *np, int64_t until, int model)
{
    const int h = me->slot;
    for (int again = 1; again;) {
        again = 0;
        for (int i = 0; i < g_ncarry[h] && !again; i++) {
            xw_carry *c = &g_carry[h][i];
            const xw_item *ci = &c->T->list[h][c->k];
            const int ce = ci->entry;
            int go = 0, fail = ev_expired(c->T, c->ep, c->base, ce);
            if (!fail) go = model >= 0 ? c->T->e[ce].model == model && in_progress(c->T, c->ep, ce)
                                       : deps_done(c->T, c->ep, c->tix, ce) && xw_os_now_ns() + c->T->e[ce].dur_ns <= until;
            if (!fail && !go) continue;
            const xw_carry cc = *c;
            memmove(&g_carry[h][i], &g_carry[h][i + 1], sizeof(xw_carry) * (size_t)(--g_ncarry[h] - i));
            if (fail) drop_item(cc.T, me, cc.ep, ci, 1);
            else run_item(cc.T, me, cc.ep, cc.base, cc.tix, ci, 1);
            again = 1;
        }
        for (int q = 0; q < *np && !again; q++) {
            const xw_item *pi = &T->list[h][pend[q]];
            const int pe = pi->entry;
            int go = 0, fail = ev_expired(T, ep, base, pe);
            if (!fail) go = model >= 0 ? T->e[pe].model == model && in_progress(T, ep, pe)
                                       : deps_done(T, ep, tix, pe) && xw_os_now_ns() + T->e[pe].dur_ns <= until;
            if (!fail && !go) continue;
            memmove(&pend[q], &pend[q + 1], sizeof(int) * (size_t)(--*np - q));
            if (fail) drop_item(T, me, ep, pi, 1);
            else run_item(T, me, ep, base, tix, pi, 1);
            again = 1;
        }
    }
}

static void walk_epoch(xw_table *T, xw_walker *me, int ep, int64_t base, int tix)
{
    const xw_table_desc *D = T->d;
    const int h = me->slot, n = T->nlist[h];
    int pend[XW_MAXPEND], np = 0;               /* this epoch's set-aside list positions, in list order */
    for (int k = 0; k < n; k++) {
        const xw_item *it = &T->list[h][k];
        const xw_entry_desc *e = &D->ent[it->entry];
        if (it->role == 1) {
            const xw_entry_rt *r = &T->e[it->entry];
            team_serve(&T->teams[r->team], it->wid, (uint32_t)(ep + 1) * (uint32_t)D->nent + (uint32_t)e->id + 1u);
            continue;
        }
        if (np || g_ncarry[h]) {
            /* ready set-aside entries run in the idle time before this entry's gate, if they end before it; a job of
             * this entry's model in progress among them completes first */
            const int64_t gate = e->root && T->H > 0 ? base + T->e[it->entry].start_ns : 0;
            run_aside(T, me, ep, base, tix, pend, &np, gate, -1);
            run_aside(T, me, ep, base, tix, pend, &np, 0, T->e[it->entry].model);
        }
        if (np < XW_MAXPEND && defer_wanted(T, ep, base, it) && !defer_hold(T, ep, base, tix, h, k)) {
            pend[np++] = k;
            atomic_fetch_add_explicit(&T->ndefer, 1, memory_order_relaxed);
            continue;
        }
        /* an entry that depends on a set-aside one: the set-aside entries before it run first (in order, blocking) */
        for (int p = 0; p < e->npred && np; p++)
            if (e->eoff[p] == 0)
                for (int q = 0; q < np; q++)
                    if (T->list[h][pend[q]].entry == e->pred[p]) {
                        for (int x = 0; x <= q; x++) {
                            const xw_item *xi = &T->list[h][pend[x]];
                            if (ev_expired(T, ep, base, xi->entry)) drop_item(T, me, ep, xi, 1);
                            else run_item(T, me, ep, base, tix, xi, 1);
                        }
                        memmove(&pend[0], &pend[q + 1], sizeof(int) * (size_t)(np - q - 1));
                        np -= q + 1;
                        break;
                    }
        run_item(T, me, ep, base, tix, it, 0);
    }
    /* end of the list: set-aside entries that are ready and can end before the table does run now; event work carries
     * over into the next tables (its own deadline decides: DESIGN.md "Events"); other set-aside entries are shed so
     * that the next epoch's entries are never held behind them */
    run_aside(T, me, ep, base, tix, pend, &np, base + T->H, -1);
    for (int q = 0; q < np; q++) {
        const xw_item *pi = &T->list[h][pend[q]];
        if (T->evt[D->ent[pi->entry].node] && g_ncarry[h] < XW_MAXPEND) {
            g_carry[h][g_ncarry[h]++] = (xw_carry){T, ep, tix, pend[q], base};
            atomic_fetch_add_explicit(&T->ncarry, 1, memory_order_relaxed);
        } else drop_item(T, me, ep, pi, 0);
    }
}

/* end of the run: carried event work runs now (no periodic work is left) unless its deadline has expired */
static void carry_flush(xw_walker *me)
{
    const int h = me->slot;
    while (g_ncarry[h]) {
        const xw_carry c = g_carry[h][0];
        memmove(&g_carry[h][0], &g_carry[h][1], sizeof(xw_carry) * (size_t)(--g_ncarry[h]));
        const xw_item *ci = &c.T->list[h][c.k];
        if (ev_expired(c.T, c.ep, c.base, ci->entry)) drop_item(c.T, me, c.ep, ci, 1);
        else run_item(c.T, me, c.ep, c.base, c.tix, ci, 1);
    }
}

static void walk(xw_table *T, xw_walker *me, int t)
{
    const int64_t t0 = g_hk && g_hk->now ? 0 : T->t0;         /* virtual time starts at 0 (k3-forest-sim serve) */
    for (int ep = 0; ep < T->d->epochs; ep++) {
        if (g_hk && g_hk->epoch_gate && !g_hk->epoch_gate(g_hk->ctx, t, ep)) break;
        walk_epoch(T, me, ep, t0 + (int64_t)ep * T->H, -1);
    }
    carry_flush(me);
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
    if (g_hk && g_hk->latch_wait) g_hk->latch_wait(g_hk->ctx, at);        /* virtual time: the host's windows */
    else if (xw_os_now_ns() < at && !atomic_load_explicit(&g_stop, memory_order_relaxed)) sleep_until(at);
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
    carry_flush(me);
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
        else walk(g_tabs[t], me, t);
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
        uint64_t n[5] = {0};
        for (int h = 0; h < XW_MAXW; h++)
            for (int r = 0; r < T->nrec[h]; r++) {
                const xw_rec *x = &T->rec[h][r];
                if (D->ent[x->entry].node == i && x->status >= 0 && x->status <= 4) n[x->status]++;
            }
        const uint64_t np = atomic_exchange_explicit(&((xw_table *)T)->nprot[i], 0, memory_order_relaxed);
        printf("SHED table=%s node=%s class=%d shed_jobs=%llu shed_protect=%llu skipped_entries=%llu run_entries=%llu\n",
               D->path, D->nodes[i].name, T->ncls[i], (unsigned long long)n[2], (unsigned long long)np,
               (unsigned long long)n[1], (unsigned long long)n[0]);
    }
    if (cfg->defer)
        printf("DEFER table=%s deferred_entries=%u carried_entries=%u\n", D->path,
               atomic_exchange_explicit(&((xw_table *)T)->ndefer, 0, memory_order_relaxed),
               atomic_exchange_explicit(&((xw_table *)T)->ncarry, 0, memory_order_relaxed));
    for (int i = 0; i < D->nnodes; i++)
        if (T->evt[i])
            printf("EVENT table=%s node=%s failed_jobs=%u\n", D->path, D->nodes[i].name,
                   atomic_exchange_explicit(&((xw_table *)T)->nfail[i], 0, memory_order_relaxed));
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
    g_hk = hooks;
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
        const int drv = hooks && hooks->drive;            /* virtual time: bases from 0, the drive's windows */
        g_t0_ns = drv ? 0 : xw_os_now_ns() + cfg->t0_lead_ns;
        for (int t = 0; t < ntab; t++) tabs[t]->t0 = g_t0_ns;
        atomic_store_explicit(&g_t0_word, 1u, memory_order_seq_cst);
        xw_os_wake32(&g_t0_word);
        /* measured window: base(mode_warm) .. base(E - 1) + H(mode(E - 1)), known once those epochs are latched */
        const int wg = cfg->mode_warm < E ? cfg->mode_warm : E - 1;
        int64_t wend = 0, stop_at = 0;
        int wstate = 0;
        if (drv) {
            hooks->drive(hooks->ctx, -1, NULL);
            stop_at = xw_os_now_ns() + (int64_t)(cfg->grace_s * 1e9);
            wstate = 3;
        }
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
            walk(T, me, t);
            me->cnt.cpu_ms = (double)(xw_os_thread_cpu_ns() - c0) / 1e6;
            me->cnt.breaths = t_breaths;
        } else {
            barrier_wait(&g_bar);
            g_t0_ns = xw_os_now_ns() + cfg->t0_lead_ns;
            atomic_store_explicit(&g_t0_word, (uint32_t)t + 1, memory_order_seq_cst);
            xw_os_wake32(&g_t0_word);
            const int64_t wstart = g_t0_ns + (int64_t)D->warm * H, wend = g_t0_ns + (int64_t)D->epochs * H;
            if (hooks && hooks->drive) hooks->drive(hooks->ctx, t, T);   /* request-driven: releases epochs */
            if (H > 0 && !(hooks && hooks->drive)) {               /* vq-integ: the window sleeps end early when a stop was requested (xw_stop_request) */
                sleep_until_or_stop(wstart);
                if (hooks && hooks->window) hooks->window(hooks->ctx, t, 0);
                sleep_until_or_stop(wend);
                if (hooks && hooks->window) hooks->window(hooks->ctx, t, 1);
            }
            /* watchdog: raise stop at the duration (corun tables) or at the end + grace; abort if the drain does not
             * finish within kill_after of that (a hang must not keep FIFO threads on the cores) */
            const int64_t stop_at = hooks && hooks->drive ? xw_os_now_ns() + (int64_t)(cfg->grace_s * 1e9)
                                  : D->dur_s > 0 ? g_t0_ns + (int64_t)(D->dur_s * 1e9)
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
                int64_t to = cfg->watch_poll_ns;
                if (to <= 0) {             /* block until the walkers finish or the next stop / kill time */
                    const int64_t nxt = stop_at && !atomic_load(&g_stop) ? stop_at : kill_at;
                    to = nxt ? (nxt - now > 1000000 ? nxt - now : 1000000) : 0;
                }
                xw_os_wait32(&g_fin, f, to);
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
        if (cfg->quiet_mask >> t & 1) {
            for (int h = 0; h < XW_MAXW; h++)
                if (g_used[h]) memset(&g_w[h].cnt, 0, sizeof g_w[h].cnt);
            continue;
        }
        printf("RESULT mm table=%s entries=%d epochs=%d hyper_ms=%.3f records_run=%llu skipped=%llu dropped_jobs=%llu "
               "stopped=%llu stop_raised=%d shed=%d fifo=%d\n", D->path, D->nent, D->epochs, D->hyper_ms,
               (unsigned long long)nrun, (unsigned long long)nskip, (unsigned long long)ndrop,
               (unsigned long long)nstop, stopped, cfg->shed, cfg->fifo);
        shed_report(T, cfg);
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
            if (c->lost_suspect)
                printf("MMWAKE hart=%d lane=%d lost_wake_suspects=%llu late=%llu sent_edge=%llu sent=%llu "
                       "sent_max_us=%lld sent_edge_max_us=%lld\n", g_w[h].hart, g_w[h].lane, (unsigned long long)c->lost_suspect,
                       (unsigned long long)c->lost_late, (unsigned long long)c->lost_sent_edge,
                       (unsigned long long)c->lost_sent, (long long)(c->lost_sent_max_ns / 1000),
                       (long long)(c->lost_edge_max_ns / 1000));
            if (c->lost_suspect)
                printf("MMDEADLINE hart=%d lane=%d cross=%llu pre=%llu straddle=%llu cross_min_us=%lld pre_max_us=%lld\n",
                       g_w[h].hart, g_w[h].lane, (unsigned long long)c->dl_cross, (unsigned long long)c->dl_pre,
                       (unsigned long long)c->dl_straddle, (long long)(c->dl_cross_min_ns / 1000),
                       (long long)(c->dl_pre_max_ns / 1000));
            memset(&g_w[h].cnt, 0, sizeof g_w[h].cnt);
        }
    }
    if (!cfg->inline_single)
        for (int c = 0; c < XW_MAXW; c++)
            if (g_used[c]) xw_os_thread_join(&g_w[c].th);
    return 0;
}
