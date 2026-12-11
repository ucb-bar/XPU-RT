/* xw.h -- XPU-RT canonical walker (core API).
 *
 * The walker executes a static XPU-RT table (MMTABLE 1/2/3, see DESIGN.md "Table format"): per-hart ordered lists of
 * entries, each entry a unit range [u0, u1) of one model's job on a set of harts. The core is the mm walker of the ModelBlaster plan
 * interpreter (interp/core/mb_interp_mm.c) with its OS calls moved behind xw_os.h and its model code behind an executor
 * (xw_exec). It keeps the legacy interpreter walker's semantics: done stamps (epoch + 1) with waiter masks and per-walker wait words,
 * bounded spin then sleep, time-gated job releases (root entries), fixed teams (lowest hart = master, the others
 * serve its fork-join calls), S8 priority lanes, the per-entry IMPL field, shedding, the stop / watchdog logic, and
 * static-cyclic (epochs x hyperperiod) or one-shot (epochs 1) execution.
 */
#ifndef XW_H
#define XW_H

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XW_MAXH 24                      /* harts: CPU harts 0 .. XW_NCPUH-1, accelerator proxy harts above */
#define XW_NCPUH 16                     /* CPU harts that can carry an S8 lane walker */
#define XW_LANE0 XW_MAXH                /* walker slot of CPU hart h's lane walker: XW_LANE0 + h */
#define XW_MAXW (XW_LANE0 + XW_NCPUH)   /* walker slots (<= 64: waiter masks are 64-bit) */
#define XW_LANE_FILE0 32                /* table list label of hart h's lane list: 32 + h */
#define XW_MAXPRED 6
#define XW_MAXKIND 8

/* ---- table description: what a text table or a generated C array holds ----------------------------------------- */
typedef struct {
    const char *name, *model;           /* node name, model name (resolved through the executor) */
    double period_ms, deadline_ms;
    int lane;                           /* MMTABLE >= 2: S8 lane boost (0 = the hart's shared walker) */
} xw_node_desc;

typedef struct {
    int id, node, inst, group, job, u0, u1;
    double start_ms, dur_ms, rem_ms, rel_ms, dl_ms;
    int root, ncpu, npred, impl;        /* impl: MMTABLE 3 per-entry implementation (0 = default) */
    int8_t cpus[XW_MAXH];
    int32_t pred[XW_MAXPRED];
    int32_t eoff[XW_MAXPRED];           /* epoch offset of each predecessor (1 = previous hyperperiod) */
} xw_entry_desc;

typedef struct {
    int label, n;                       /* label: hart h, or XW_LANE_FILE0 + h (lane list); legacy 16 + h (see DESIGN) */
    const int32_t *ids;
} xw_list_desc;

typedef struct {
    const char *path;                   /* source (file name, or the generated array's name) for messages */
    int version;                        /* MMTABLE 1, 2 or 3 */
    double hyper_ms, dur_s;             /* hyper_ms 0: no gates (epochs back to back); dur_s > 0: stop at t0 + dur_s */
    int epochs, warm;                   /* epochs 1 = one-shot */
    int nnodes, njobs, nent, nlists;
    const xw_node_desc *nodes;
    const xw_entry_desc *ent;
    const xw_list_desc *lists;
} xw_table_desc;

/* ---- teams --------------------------------------------------------------------------------------------------------- */
typedef struct xw_team xw_team;
typedef void (*xw_range_fn)(void *ctx, int64_t u0, int64_t u1, int wid);
int xw_team_size(const xw_team *T);
/* fork-join over the team: fn over [0, n) split statically (contiguous, worker w gets [n w / nw, n (w+1) / nw)) or
 * dynamically (team_dyn: chunks of max(grain, n / 4nw) from a shared counter); returns when every worker is done.
 * Called by the master of a team entry from inside xw_exec.run. */
void xw_team_parallel(xw_team *T, int64_t n, int64_t grain, xw_range_fn fn, void *ctx);
int xw_team_static(void);
/* RLIMIT_RTTIME breath (config breath_ns): executors call it at unit boundaries, as the legacy interpreter walker's run_units did */
void xw_breath(void);
/* the calling walker's current team (its width-1 solo team outside team entries); NULL off walker threads */
xw_team *xw_cur_team(void);

/* ---- platform: harts, kinds, placement ----------------------------------------------------------------------------- */
typedef struct xw_platform {
    const char *name;
    int8_t kind[XW_MAXH];               /* kind of hart h */
    char letter[XW_MAXKIND];            /* MODEL@K suffix letter of each kind */
    uint8_t accel[XW_MAXKIND];          /* accelerator kind: proxy-hart walkers, width-1 entries, nothing prepared */
    int16_t proxy_cpu[XW_MAXH];         /* host CPU of an accelerator proxy hart (-1 = not pinned) */
    /* place the calling CPU-hart walker before any vector frame exists (K3: mb_place_current_thread); NULL: pin to
     * the CPU with the hart's number */
    int (*place)(int hart);
    int cpu_of_hart[XW_MAXH];           /* CPU passed to xw_os_thread_start / pin (default: h) */
} xw_platform;
/* K3: harts 0-7 X100 (X), 8-15 A100 (A); VENTUNO Q (vq): 0-3 A78C (B), 4-7 A55 (L); both: 16, 17, 19-23 HTP lanes (H),
 * 18 GPU (G). flat: every hart kind 0 (letter C), proxies as above. */
void xw_platform_k3(xw_platform *p);
void xw_platform_vq(xw_platform *p);
void xw_platform_flat(xw_platform *p);

/* one dispatch as the executor sees it */
typedef struct xw_call {
    int model, kind, impl;              /* resolved model, hart kind, MMTABLE 3 impl */
    int u0, u1;                         /* unit range [u0, u1) of the model's job program */
    int entry, node, inst, group, job, epoch;
    xw_team *team;                      /* the entry's team (the walker's solo team for width-1 entries) */
} xw_call;

/* ---- executor ----------------------------------------------------------------------------------------------------- */
/* An executor owns the models: it resolves the names a table uses, prepares per-kind copies, and runs unit ranges.
 * Back ends: exec/interp (the plan interpreter: packed IR plans run at run time; K3, VENTUNO,
 * host, Spike), exec/codegen (per-model generated
 * functions: FireSim / Chipyard bare metal on Zephyr, K1 codegen), exec/synth (synthetic units for tests). */
typedef struct xw_exec {
    void *ctx;
    /* index of model NAME: exactly NAME, else the first NAME@K; -1 if none */
    int (*model_index)(void *ctx, const char *name);
    /* the model an entry of kind `letter` runs: BASE@letter if loaded (BASE = model's name without @K), else model */
    int (*model_for_kind)(void *ctx, int model, char letter);
    /* validate one entry at table load; NULL = fine, else the message the walker dies with */
    const char *(*check_entry)(void *ctx, int model, int kind, int accel, int impl, int u0, int u1);
    /* a walker thread starts (before prepare): set the thread's default team (plan interpreter: mbpi_cur_team = solo) */
    void (*thread_init)(void *ctx, xw_team *solo);
    /* prepare every model for `kind` (non-accelerator kinds; called once per used kind, by the first walker of that
     * kind, serialised by the executor) */
    void (*prepare)(void *ctx, int kind);
    /* after every walker prepared (main thread): reports; return non-zero to stop */
    int (*after_prepare)(void *ctx);
    /* non-zero if a cut before unit u of model m is unsafe (checked for every entry with u0 > 0 before its table) */
    int (*cut_unsafe)(void *ctx, int model, int u);
    /* run units [c->u0, c->u1) of model c->model with implementation c->impl on c->team; the kernels split their
     * parallel loops through xw_team_parallel(c->team, ...) */
    void (*run)(void *ctx, const xw_call *c);
    /* per-table report after the RESULT line (plan interpreter: SYNTH lines) */
    void (*table_report)(void *ctx);
    /* optional (NULL = none): a time-gated root entry of `model` on an accelerator proxy hart of `kind` is about to be
     * released at gate_ns (CLOCK_MONOTONIC ns); the walker calls this instead of its own sleep when it reaches the entry
     * before gate - gate margin. The executor may send its device a wakeup ahead of the release and block until about
     * the gate (the plan interpreter's htp kind calls htp_wait_release(gate), Q351: wakeup packet HTP_EWAKE_US before
     * the gate, return at the gate; the job is issued right after, as in the htp runtime's own periodic loops). The
     * walker spins to the gate if the executor returns early. */
    void (*release_wait)(void *ctx, int model, int kind, int64_t gate_ns);
    /* optional (vq-integ): a mode run latched a request for `mode` (xw_mode_request with prewarm set); called once, on the
     * requesting thread, before the switch boundary, and again when a switch is latched (mode_latch_ns before the
     * boundary): the executor may start non-blocking warm actions on the devices the new mode uses (GPU warm kernel
     * flushed, NPU early-wakeup packet) */
    void (*mode_prewarm)(void *ctx, int mode);
    /* optional (vq-integ2): lead (ns, <= 0 = none) of a team prewake for a time-gated root team entry of `model`: the
     * master opens the team session that long before the gate and the whole team spins to the gate (the warm primitive's
     * team spin), so the cores are out of idle when the job is released (gmpc split kind: the CPU half) */
    int64_t (*team_prewake_ns)(void *ctx, int model);
    /* optional (vq-integ2): called by the master when that prewake starts (team open): the executor may wake the
     * model's own helper threads too (gmpc split: its GPU proxy) */
    void (*team_prewake)(void *ctx, int model);
    /* optional (Q566 shedding): shed class of `model`'s node: 0 = protected (locomotion / control: never shed while its
     * job can still meet its deadline, never shed to make room), 1, 2, ... = sheddable, higher classes shed first; -1 =
     * no opinion (the core ranks such nodes rate-monotonically: shortest deadline = class 1). The plan interpreter
     * returns the models file's `shed NAME CLASS`, else 0 for diffusion students and MPC (ddpm / hddpm / gddpm / qddpm /
     * gmpc models), else -1. NULL: every node -1. */
    int (*shed_class)(void *ctx, int model);
    /* events (optional): is this table node one-shot event work (DESIGN.md "Events")? (node name, its model) */
    int (*is_event)(void *ctx, int model, const char *node);
    /* events (optional): an event job failed explicitly (its per-command deadline expired, or a team event found no
     * slot); called from the walker thread, keep it short (a robot layer hook; the plan interpreter counts) */
    void (*event_failed)(void *ctx, int model, int node, int inst, int epoch);
} xw_exec;

/* ---- run state --------------------------------------------------------------------------------------------------- */
typedef struct { int32_t entry, epoch; int64_t st, en; int16_t cpu, status; } xw_rec;   /* status: 0 run, 1 skipped
                                                                                          (job dropped), 2 dropped
                                                                                          (shed), 3 stopped */
typedef struct { int entry, role, wid; } xw_item;   /* role 0 master, 1 helper; wid = index in the entry's cpus */

typedef struct {
    int model, kind, team, impl;
    int64_t start_ns, rem_ns, dl_ns;    /* start_ms / rem_ms / dl_ms * 1e6, as the legacy interpreter walker computed them */
    int64_t dur_ns;                     /* dur_ms * 1e6 (shedding) */
    int64_t rel_ns;                     /* rel_ms * 1e6 (event deadline anchor) */
    int64_t prot_ns;                    /* shedding: the entry may start no later than base + prot_ns - dur_ns, or a
                                           later entry of a lower class on its master's list would start after its
                                           latest start (dl - rem); INT64_MAX = none */
} xw_entry_rt;

typedef struct xw_table {
    const xw_table_desc *d;
    int *node_model;                    /* per node */
    xw_entry_rt *e;                     /* per entry */
    xw_item *list[XW_MAXW];             /* per walker slot */
    int nlist[XW_MAXW];
    int nteams;
    xw_team *teams;
    _Atomic uint32_t *done;             /* done[e] = epoch + 1 */
    _Atomic uint64_t *wmask;            /* walker slots waiting on entry e */
    _Atomic uint32_t *drop;             /* drop[job] = epoch + 1 */
    _Atomic uint32_t *wsent;            /* wsent[e] = epoch + 1 once publish() has sent its wakes (wake classification) */
    _Atomic int64_t *wsent_ns;          /* the time publish() finished sending them */
    _Atomic int64_t *wbeg_ns;           /* the time publish() started sending them */
    int64_t t0, H;
    xw_rec *rec[XW_MAXW];               /* per walker slot, preallocated: masters x epochs */
    int nrec[XW_MAXW], caprec[XW_MAXW];
    int *ncls;                          /* per node: shed class (0 protected, >= 1 sheddable, higher first) */
    _Atomic uint32_t ndefer;            /* entries set aside (--defer; DESIGN.md "Deferral") */
    _Atomic uint32_t ncarry;            /* event entries carried past the end of this table into later epochs */
    uint8_t *evt;                       /* per node: one-shot event work (never shed; DESIGN.md "Events") */
    _Atomic uint32_t *nfail;            /* per node: event jobs failed (status 4) */
    _Atomic uint32_t evfail;            /* epoch + 1 of this table's last failed command (its later event entries fail too) */
    _Atomic uint32_t *nprot;            /* per node: jobs shed to protect a lower-class entry (a subset of the status 2
                                           records; the SHED report line) */
} xw_table;

typedef struct xw_config {
    const char *tag;                    /* message prefix ("k3mm" keeps the legacy interpreter walker's message prefix) */
    int fifo;                           /* walkers' SCHED_FIFO level after preparation (0 = default policy) */
    int lane_boost;                     /* S8 lane walkers: fifo + lane_boost (1-9) */
    int shed;                           /* priority shedding (Q566; DESIGN.md "Shedding"): a sheddable job (class
                                           >= 1) is dropped when its remaining work would miss its deadline, or when
                                           running the entry would push a later entry of a lower class on the same
                                           list past its latest start; a protected job (class 0) only once its
                                           deadline has passed. The plan interpreter defaults it on for --platform vq */
    const char *shed_classes;           /* "NODE:CLASS,..." overrides the executor's / default shed classes */
    int defer;                          /* (with shed) a sheddable entry (class >= 1, not a team entry) whose same-epoch
                                           dependency is not done when the walker reaches it is set aside instead of
                                           holding the list; it runs once ready, in an idle gap that ends before the next
                                           gated entry, or at the end of the list (DESIGN.md "Deferral"). The plan
                                           interpreter defaults it on for --platform vq */
    const char *event_nodes;            /* "NODE,..." one-shot event work (DESIGN.md "Events"), besides the executor's */
    int64_t event_deadline_ns;          /* event work fails explicitly (status 4) if not started by base + rel + this (5 s) */
    int team_dyn;                       /* dynamic fork split */
    int64_t spin_ns;                    /* dependency / session spin before sleeping (20 us) */
    int64_t team_spin_ns;               /* fork / join spin before sleeping (200 us) */
    int64_t breath_ns;                  /* RLIMIT_RTTIME breath under fifo (50 ms; 0 = off) */
    int64_t safety_ns;                  /* wait safety timeout (2 ms) */
    int64_t gate_margin_ns;             /* release gate: sleep to gate - margin, spin the rest (200 us) */
    int64_t t0_lead_ns;                 /* t0 = now + lead at each table start (50 ms) */
    double grace_s;                     /* stop raised at the end of the last epoch + grace (5 s) */
    int64_t kill_after_ns;              /* watchdog: abort if not drained this long after stop (10 s) */
    size_t stack_bytes;                 /* walker stacks (64 MiB on Linux) */
    int inline_single;                  /* one walker and no threads (Spike + pk): run it on the calling thread */
    /* vq-integ mode run (mode_epochs > 0): the tables are mode tables (each a static-cyclic table of one mode, its own
     * hyper_ms H_m) run as ONE sequence of mode_epochs epochs; epoch g runs the table of the mode latched for it, starting
     * at base(g) = base(g-1) + H(mode(g-1)). The mode of epoch g is latched (once, by the first walker to reach it, at
     * base(g) - mode_latch_ns at the earliest) from mode_seq[g] if >= 0, else from the latest xw_mode_request (initially
     * mode0). A table's own epochs / warm fields are ignored; cross-epoch preds wait only if that epoch ran the same mode. */
    int mode_epochs, mode_warm, mode0;
    const int *mode_seq;
    int64_t mode_latch_ns;
    int team_spin_only;                 /* fork / join waits inside a team entry never sleep (they spin): for kernels run
                                           with interrupts masked (the codegen executor's IRQ guard), where the master
                                           must not block in the scheduler (the generated walker's pool polled too) */
    int64_t watch_poll_ns;              /* main loop: wake every this many ns to check the stop / kill times (100 ms);
                                           0 = sleep until the walkers finish or the next stop / kill time */
    uint32_t quiet_mask;                /* bit t: no RESULT / MMSTAT lines for table t (an untimed warm-up table) */
} xw_config;
void xw_config_default(xw_config *c);

typedef struct xw_hooks {
    void *ctx;
    /* adjust the set of walker slots (plan interpreter: --kinds forces a walker of a kind no table uses, so it is prepared) */
    void (*adjust_used)(void *ctx, uint8_t used[XW_MAXW]);
    /* measured window of table t: which 0 = start (t0 + warm H), 1 = end (t0 + epochs H); only when H > 0 */
    void (*window)(void *ctx, int t, int which);
    /* table t drained: write its trace (records in T->rec) before the RESULT line */
    void (*table_done)(void *ctx, int t, const xw_table *T);
    /* Request-driven tables (serving; hyper_ms 0). epoch_gate: every walker calls it before epoch ep of table t; it
     * returns 1 once the epoch may start, 0 to end the table (the walker leaves its walk). drive: the main thread
     * calls it after t0 of table t; it releases epochs (through its epoch_gate) and returns when no more will be
     * released, then the drain / watchdog follows. entry_done: the master of entry e, after it ran (status 0) or
     * was skipped (status 1-3), before its done stamp is published. NULL: time-triggered tables as before. */
    int (*epoch_gate)(void *ctx, int t, int ep);
    void (*drive)(void *ctx, int t, xw_table *T);
    void (*entry_done)(void *ctx, const xw_table *T, int e, int ep, int64_t st, int64_t en, int status);
    /* Virtual time (lockstep with a simulator). now: the walk's clock (root gates, entry start / end, shedding; the
     * table's t0 is 0 on it). entry_gate: the master calls it for every entry after the predecessor waits and before
     * opening the entry's team (helpers stay parked); at_v = the root gate (base + start) or -1 for other entries; it
     * returns 1 once the entry may start, 0 to skip it (status 3). When set it replaces the core's root gate. */
    int64_t (*now)(void *ctx);
    int (*entry_gate)(void *ctx, const xw_table *T, int e, int ep, int64_t at_v);
    /* +1 / -1 around a master's sleep while it waits for its team's helpers (fork-join or session open): with virtual
     * time, a helper may be parked at its own entry_gate (an earlier item of its list belongs to a later window), so
     * such a master must not keep the window open. */
    void (*blocked)(void *ctx, int delta);
    /* Mode run on virtual time (k3-rocky loco walker): the latch of epoch g waits until the clock may pass at_v =
     * base(g) - mode_latch_ns (with --serve-periodic: a window ending past at_v has been granted, and the host's mode
     * request for it applied), instead of sleeping on the wall clock; returns early on stop. With drive set the mode run's
     * main loop calls drive(ctx, -1, NULL) (bases from virtual 0) and raises stop when it returns. */
    void (*latch_wait)(void *ctx, int64_t at_v);
} xw_hooks;

/* build the run state of a description: resolve models, check every entry, build lists and teams. On error: prints
 * "<tag>: <what> in <path>" and returns NULL. */
xw_table *xw_table_bind(const xw_table_desc *d, const xw_exec *ex, const xw_platform *pf, const xw_config *cfg);
/* vq-integ: request mode `mode` in a mode run (any thread; applies at the next epoch latched after the call); prewarm 1:
 * also call the executor's mode_prewarm(mode) once now. Ignored outside mode runs. */
void xw_mode_request(int mode, int prewarm);
/* vq-integ: per-epoch modes of the last mode run: mode, base (ns), latch time (ns), request time behind it (ns, 0 = none) */
int xw_mode_trace(int g, int *mode, int64_t *base_ns, int64_t *latch_ns, int64_t *req_ns);
/* vq-integ: raise the stop flag (the run drains as at its end; e.g. a board-in-the-loop client disconnected) */
void xw_stop_request(void);
/* hart of team member w (0 = master) */
int xw_team_hart(const xw_team *T, int w);
/* run tables in order with one walker per used slot; prints RESULT / MMSTAT lines; returns 0 or an error code */
int xw_run(xw_table **tabs, int ntab, const xw_exec *ex, const xw_platform *pf, const xw_config *cfg,
           const xw_hooks *hooks);
/* non-zero once the run's stop is raised (for hooks that wait) */
int xw_stopping(void);

/* ---- hosted helpers (xw_table_text.c; Linux and other hosted builds) --------------------------------------------- */
/* parse an MMTABLE text file (versions 1-3); NULL on error (message printed) */
xw_table_desc *xw_table_read_text(const char *path, const char *tag);
/* write the per-entry trace (the legacy interpreter walker's CSV format) */
int xw_trace_write_csv(const xw_table *T, const char *path, const char *tag);
/* print the trace as "XWREC <table>,<csv row>" lines (unhosted targets) */
void xw_trace_print(const xw_table *T, int t);

#ifdef __cplusplus
}
#endif
#endif
