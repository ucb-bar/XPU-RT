# XPU-RT canonical walker

One table walker for every board, the successor of the legacy interpreter walker (the mm walker of ModelBlaster's plan
interpreter, `interp/core/mb_interp_mm.c`). The plan interpreter runs packed IR plans at run time; the codegen executor
runs generated per-dispatch functions. Its walker core
is split from the OS and from the models and runs on Linux (K1, K3, VENTUNO, host, Spike) and Zephyr
(FireSim / Chipyard). Decision: TODO_gaps Q482 (Dima, 2026-12-01). Development only: no Fig 5.10 build uses this
code before 2026-12-04.

```
runtime/walker/
  include/xw.h, include/xw_os.h     core API (tables, teams, executor, platform, run) and OS layer
  src/xw_core.c                     walker core: teams, done stamps and wakes, walk loop, walker threads, watchdog
  src/xw_os_linux.c                 OS layer: pthreads, futex, SCHED_FIFO, CLOCK_MONOTONIC
  src/xw_os_zephyr.c                OS layer: k_thread + k_thread_cpu_pin, k_condvar parking lot, k_cycle_get_64
  src/xw_table_text.c               MMTABLE text reader and CSV trace writer (hosted builds only)
  exec/interp/xw_interp.c           plan-interpreter executor + the interpreter's `mm` command (drop-in for the legacy interpreter walker)
  exec/interp/xw_interp_mb.h        the interpreter API (mbpi_ names; a name map for trees before the ModelBlaster rename)
  exec/codegen/                     codegen executor (per-dispatch generated functions) + modelblaster_pool shim
  exec/synth/                       synthetic executor (tests) + hosted driver
  tools/xw_table.py                 table read / write / check, `to-c` (C array for Zephyr), trace order and gate checks
  tests/host/test_parity_legacy.py    canonical vs the legacy interpreter walker with real IR models
  tests/zephyr_app/                 Zephyr app (qemu_riscv64 SMP): compiled-in tables, synth + codegen executors
  Makefile                          plan-interpreter builds with the canonical walker (build/xw_interp_<target>; host,
                                    k3, spike, spike_ime, arm, ventuno), old-name symlinks for one release
```

## 1. Audit of the existing walkers

Sources: the legacy interpreter walker at ModelBlaster e108f141 (XPU-RT main's pin; it carries the VENTUNO kinds) and vsros-a9-k3-dc16
(d31ce30d, 82e6b46c, e2832c14); K1 = `pipeline/generate_xpurt_main_static.py` (ST) at e108f141 plus the K1 sweep's
a1ba2350 / 649e14dc; FireSim = `pipeline/generate_xpurt_main.py` (strict generator) on vsros-firesim c10424d5,
built by /scratch2/dima/vsros_sweep/firesim/scripts/build_xpurt.sh; STACK_MANIFEST.md "Walker-mode audit (A16)".

| feature | K1 static (ST, generated) | K3 legacy interpreter walker (vsros-a9-k3 / -dc16) | VENTUNO legacy interpreter walker (e108f141, ventuno-xpurt) | FireSim Zephyr (strict generator) |
| --- | --- | --- | --- | --- |
| table | generated C: `xpurt_sched_entry_t TABLE[]` + per-worker `xs_item_t` program (ingest `--static-program-json`) | MMTABLE 1/2 text (dc16: 3), read at start | MMTABLE 1/2 text | generated C `TABLE[]` sorted by start, one-shot unrolled over the horizon |
| dispatch | dispatch = one IR op group of a codegen model | entry = unit range [u0, u1) of a model's job program (ops + glue) | same + accelerator units (QNN, htp, aocl, ORT) | dispatch = one IR op group |
| deps | producer worker's prefix counter, same-worker edges elided, transitive reduction, instance-order edges (sinks k-1 -> roots k); spin `XPURT_SPIN_US` then futex on own word | done stamp per entry (epoch + 1), waiter mask, own futex word; spin 20 us then futex, 2 ms safety | same | one `k_sem` per entry, take + re-give per dep, `K_FOREVER` |
| teams | static gangs: master `gang_open` / `gang_close`, helpers `gang_serve` at the same list position | same idea: teams per distinct CPU set, sessions + forks, static contiguous split | same, `--team-dyn` (dynamic split, default on vq) | A28 shard cells: persistent pool helper threads + per-hart pthread mutexes in ascending order |
| lanes / priority | `XPURT_RT_PRIO` (K1 primary arm: 0 = SCHED_OTHER), S8 lanes in a sensitivity build only | S8 lanes (MMTABLE 2, lane walker at fifo + boost); FIFO 20 via k3_rt_run.sh, RLIMIT_RTTIME breath | same, plus proxy harts 16-23 for HTP / GPU lanes | none; IRQs masked around each kernel (`XPURT_IRQ_GUARD`) |
| cyclic | epochs x H supported; K1 ran cycles=1 (one-shot in practice) | static-cyclic: epochs (1 warm + measured) x H | static-cyclic (2 epochs) | one-shot |
| release gating | roots (no data deps) at t0 + cycle H + start; sleep to 50 us before, then spin; rdtime 24 MHz; run-ahead on (`XPURT_SKIP=1`) | roots (`root` field = first group of a job) at t0 + ep H + start; sleep to 200 us before, then spin; interior groups work-conserving; strict list order | same | `dispatch_id == 0` of each instance; spin with `k_yield` on `k_cycle_get_64` (mtime 1 MHz) |
| per-entry impl | `--impl-backends kind:impl=backend` (a1ba2350, k1a41 only) | dc16: MMTABLE 3 IMPL (0 default, 1 dc copy), `--dc-mix` third copy | MODEL@K per kind (no IMPL field) | `impl` selects the backend |
| errors | FATAL on missing impl; waits re-arm forever in 2 ms slices | table validation at load (exit 2), unsafe-cut refusal, watchdog: stop at end + grace, `_exit(3)` 10 s later; shedding (`--shed`) | same | hang on a missing dep; HTIF exit 1 on failure (A28) |
| trace | `MODELBLASTER_XPURT_TRACE` CSV after join (+ binary trace, slice trace) | `OUT.<i>.csv` (entry, epoch, node, inst, group, job, start_ns, end_ns, cpu, status, t0_ns), RESULT / MMSTAT lines, /proc/stat snapshots | same | `MODELBLASTER_XPURT_TRACE` CSV, compact mode for > 5000 entries |
| Fig 5.10 relied on | static program run for 1 cycle, SCHED_OTHER, run-ahead, warm-up, gangs in shard cells, release tick (k1a27/k1a41 only), per-dispatch impls (k1a41 only, provisional) | A9 / legged: FIFO 20, shed 0, CP-SAT tables, 1 warm + 1 measured epoch, static teams; no lanes in the presented cells | A9 / A10: teams, team-dyn, HTP proxy lanes | per-hart workers, IRQ guard, one-shot, 9 composite-pool shard cells + 14 singletons |

Semantic differences that change timing between today's walkers (and so between today's results and a canonical
rerun):

1. Run-ahead: K1 lets a worker run a later independent item when its head is blocked; the legacy interpreter walker and FireSim keep strict
   list order. The canonical walker keeps strict order, as the legacy interpreter walker does.
2. Wait primitive: K1 waits on reduced prefix edges, the legacy interpreter walker on per-entry stamps with registered waiters (both spin then
   futex); FireSim blocks on `k_sem` with IRQs masked during kernels, so its wakes can be late by a kernel call.
3. What is gated: K1 gates graph roots, the legacy interpreter walker the first group of a job (the `root` field), FireSim `dispatch_id 0`.
   For single-root chains these agree; for multi-root graphs FireSim gates fewer dispatches.
4. Gate wait: sleep-then-spin with 50 us (K1) or 200 us (the legacy interpreter walker) margin vs FireSim's `k_yield` spin.
5. Instance-order edges: K1 adds sinks(k-1) -> roots(k); the legacy interpreter walker's tables carry the same edge as an explicit pred (job k
   after job k-1 of a node, epoch offset 1 across H); FireSim has only data and time_dep edges.
6. Start: K1 warms each thread and releases at a common tick; the legacy interpreter walker starts tables at t0 = now + 50 ms after a barrier;
   FireSim takes run_t0 before creating threads (14-19 us skew between workers).
7. Gangs: K1 and the legacy interpreter walker use the walker threads themselves at fixed list positions; FireSim uses pool helper threads
   and hart mutexes granted in arrival order.
8. Policy: K1 SCHED_OTHER, K3 FIFO 20, VENTUNO FIFO, FireSim one Zephyr priority with IRQs masked.
9. Clocks: rdtime 24 MHz (K1), CLOCK_MONOTONIC (K3, VENTUNO), mtime 1 MHz with a 100 us tick (FireSim).
10. Epochs: every presented arm ran one measured pass; a canonical cyclic run (warm + measured epochs) adds
    carry-over between epochs that no one-shot arm measured.

## 2. Design

### 2.1 Core (xw_core.c)

A port of the legacy interpreter walker, kept the same: done stamps (`done[e] = epoch + 1`), waiter masks and
per-walker wait words, publish-then-read-mask / register-then-recheck (no lost wakes), bounded spin (20 us
dependencies and sessions, 200 us forks) then a 2 ms-bounded sleep, teams with sessions (token
`(ep + 1) * nent + id + 1`) and forks, static or dynamic fork split, root entries gated at
`t0 + ep * H + start` (sleep to `gate - margin`, spin the rest), interior groups work-conserving, shedding, drop
flags, the stop flag and the watchdog main loop, S8 lane walkers at `fifo + lane_boost`, walker slots 0-23 (harts,
16-23 accelerator proxies) and 24-39 (lane walkers of CPU harts 0-15), MMTABLE 1/2/3. Static-cyclic = `epochs` x
`hyper_ms`; one-shot = `epochs 1` (FireSim's current harness: `hyper_ms` H with gates, or 0 for back to back).
Changes from the legacy interpreter walker, none of them to dispatch order or gating:

- records are preallocated (masters x epochs) instead of grown with realloc during the walk;
- the start barriers are an atomic counter + wait32 instead of `pthread_barrier_t`;
- hart kinds, kind letters, proxy CPUs and placement come from an `xw_platform` (k3, vq, flat);
- `inline_single` (Spike + pk, no clone): one walker runs on the calling thread;
- the gate margin is `max(200 us, xw_os_sleep_slack_ns())`, which is 200 us on Linux and two ticks on Zephyr;
- the walker core is built without the vector extension on riscv64, so no vector spill slots exist before a
  walker thread is placed (the legacy interpreter walker got the same from a noinline trampoline; checked: `walker_entry`, `walker_body`,
  `walk`, `xw_team_parallel` contain no vector instructions in the K3 build).

### 2.2 OS layer (include/xw_os.h)

```c
int     xw_os_thread_start(xw_os_thread *t, void (*fn)(void *), void *arg, size_t stack, int cpu, int slot);
void    xw_os_thread_join(xw_os_thread *t);
int     xw_os_pin_self(int cpu);                 /* Linux: pthread_setaffinity_np; Zephyr: pinned at start */
int     xw_os_set_rt_prio_self(int level);       /* Linux: SCHED_FIFO level; Zephyr: max(0, NUM_PREEMPT - 1 - level) */
const char *xw_os_strerror(int code);
int     xw_os_cur_cpu(void);
int64_t xw_os_now_ns(void);                      /* CLOCK_MONOTONIC | k_cycle_get_64 */
void    xw_os_sleep_until_ns(int64_t t);         /* clock_nanosleep ABSTIME | k_sleep(K_NSEC(t - now)) */
void    xw_os_sleep_ns(int64_t ns);
int64_t xw_os_sleep_slack_ns(void);              /* 0 | 2 ticks */
int64_t xw_os_thread_cpu_ns(void);
void    xw_os_relax(void);                       /* nop / pause / yield */
int     xw_os_wait32(_Atomic uint32_t *w, uint32_t v, int64_t timeout_ns);  /* 0 woken, -1 timeout, 1 not slept */
void    xw_os_wake32(_Atomic uint32_t *w);       /* wake all */
void   *xw_os_calloc(size_t n, size_t sz);  void xw_os_free(void *p);  void xw_os_abort(int code);
```

Atomics are C11 `<stdatomic.h>` on every target (GCC on x86-64, riscv64 with A, aarch64), so they are not wrapped.
Zephyr back end [D]: wait / wake on a 32-bit word is a parking lot of 64 buckets (`k_mutex` + `k_condvar`, hashed
by address). `k_futex` needs `CONFIG_USERSPACE` (kernel-object lookup), which the FireSim builds do not enable, and
one `k_sem` per entry (FireSim today) does not give "sleep while *w == v" semantics on arbitrary words (teams,
barriers). Threads are `k_thread_create(K_FOREVER)`, `k_thread_cpu_pin`, `k_thread_start`
(`CONFIG_SCHED_CPU_MASK_PIN_ONLY`, as the FireSim overlay), with static stacks. TLS is `__thread`
(`CONFIG_THREAD_LOCAL_STORAGE`). Zephyr version: the FireSim flow's ucb-bar Zephyr 4.2.99 (bfd185ff, XPU-RT main's
zephyr-chipyard-sw pin 04f51b5); that is what the test app is built against.

### 2.3 Executor interface (include/xw.h)

```c
typedef struct xw_call {
    int model, kind, impl, u0, u1;               /* units [u0, u1) of the model's job program, MMTABLE 3 impl */
    int entry, node, inst, group, job, epoch;
    xw_team *team;                               /* the entry's team, or the walker's solo team */
} xw_call;
typedef struct xw_exec {
    void *ctx;
    int  (*model_index)(void *ctx, const char *name);              /* NAME, else first NAME@K; -1 */
    int  (*model_for_kind)(void *ctx, int model, char letter);     /* BASE@letter if present, else model */
    const char *(*check_entry)(void *ctx, int model, int kind, int accel, int impl, int u0, int u1);
    void (*thread_init)(void *ctx, xw_team *solo);
    void (*prepare)(void *ctx, int kind);                          /* once per used non-accelerator kind */
    int  (*after_prepare)(void *ctx);
    int  (*cut_unsafe)(void *ctx, int model, int u);
    void (*run)(void *ctx, const xw_call *c);
    void (*table_report)(void *ctx);
    void (*release_wait)(void *ctx, int model, int kind, int64_t gate_ns);  /* optional: accelerator wakeup before a gated release */
} xw_exec;
int  xw_team_size(const xw_team *T);
void xw_team_parallel(xw_team *T, int64_t n, int64_t grain, xw_range_fn fn, void *ctx);  /* fork-join over the team */
int  xw_team_static(void);
void xw_breath(void);                                              /* RLIMIT_RTTIME breath at unit boundaries */
```

Back ends:

- **exec/interp** (K3, VENTUNO, host, Spike, and K1 if the interpreter's RVV kernels are used there): the legacy interpreter walker's model
  half unchanged (IR graphs, ddpm / chunk glue, QNN / htp / aocl / ORT units, synth units), plus the dc16 additions (dc
  and args lines, MMTABLE 3 copies, `--dc-mix`, `--poison`). It defines `mbpi_mm_main` and the team hooks the interpreter
  calls (`mbpi_team_size / _parallel / _static`), so the binary links `xw_interp.c` + the core instead of the legacy
  walker and its `mm` command keeps its CLI, files and output lines. It also carries k3-kern-m5's walker changes
  (6399b9c9: producer-side plane writes off for models that run on both kinds, the MMPW line, cuts next to ops the
  direct-conv plan skipped open no chain). It builds against the renamed ModelBlaster (branch plan-interp-rename:
  `interp/`, `mb_interp.h`, `mbpi_` API) and, through `xw_interp_mb.h`, against the trees from before the rename (pin,
  vsros-a9-k3-dc16, k3-kern-m5); the Makefile detects the layout. No ModelBlaster source change is needed. The dc symbols (`k3_dc`,
  `k3_dc_ops`, `k3_dc_span`) are weak references, so one source builds against the pin (no direct conv; a dc line
  on a real model is refused) and against vsros-a9-k3-dc16 / k3-dconv.
- **exec/interp, VENTUNO devices (vq-devices, 2026-12-01)**: `model NAME hddpm PLAN WIN SCHED TEMB` runs a DDPM
  denoiser (the DiffuseLoco student) on the htp kind with the ddpm glue around STEPS x the htp graph (one unit per op,
  so the job can be cut at any op boundary of any step; same arithmetic as `htp ddpm`); `env K=V ...` lines in the models
  file set per-plan htp flags for the model lines after them. The NPU is one device: htp ranges of different H lanes are
  serialised by a process mutex (the htp host runtime keeps one in-flight range). Time-gated root entries on an H lane
  call `release_wait`, which sends the Q351 early wakeup (`htp_wait_release(gate)`: packet `HTP_EWAKE_US` = 1000 us
  before the gate, return at the gate; `--htp-ewake 0` disables it). `HTPBUSY` reports the NPU busy time over the
  measured window (DSP-side range spans and host mutex time) and the early wakeups sent / late. Host tests on an htp mock:
  `make host_htpmock`, `tests/host/test_vq_devices.py` (in `tests/run_tests.sh` with `MODELS=`).
- **exec/codegen** (FireSim / Chipyard, K1 codegen): a model is a table of ModelBlaster's generated dispatch
  functions per impl (`MODEL_<M>_DISPATCH_FNS_<BS>[]`, `void fn(model_<m>_state_t *)`), a state pointer and a small
  bind hook (`st->pool = team; st->buf_set = inst % n_buf_sets`). The kernels' `modelblaster_pool_parallelize_1d`
  reaches the entry's team through `xw_mbpool_shim.c`, linked instead of `modelblaster_pool.c`: a pool handle is an
  `xw_team`. Optional `fence rw,rw` per dispatch (K1 ST did this).
- **exec/synth**: the legacy interpreter walker's synthetic units (64 LCG items per unit, split over the team, checked).

### 2.3a Shedding (Q566, 2026-12-02)

Plans for the VENTUNO Q are capped at a modelled per-device utilisation of 0.91 (xpu-rt/util_cap.py; above it the
solver degrades fidelity along the workload's ladder or reports the table infeasible). Shedding covers what the model
misses at run time; the plan interpreter turns it on by default for `--platform vq` (`--shed 0` opts out; other
platforms keep the old default, off).

- Classes, per node: `--shed-class NODE:CLASS,...`, else the executor (plan interpreter: a models-file line
  `shed NAME CLASS`, else class 0 for diffusion students and MPC: `ddpm` / `hddpm` / `gddpm` / `qddpm` / `gmpc`
  models), else a rate-monotonic rank among the remaining nodes (shortest deadline = class 1). Class 0 is protected,
  higher classes are shed first.
- At each entry's start (master walker, time `st`, epoch base `base`): a job of class >= 1 is dropped when its
  remaining planned work would miss its deadline (`st + rem > base + dl`, the old rule), or when running the entry
  would make a later entry of a lower class on the same list start after its latest start (`st + dur > base + prot`,
  with `prot` = min over those entries, up to one hyperperiod ahead, of `dl - rem` minus the planned durations of the
  lower-class entries in between; a mode run assumes the same table in the next epoch). A protected job is dropped
  only once its deadline has passed before it starts (a stale output). A sheddable root entry that these rules would
  drop at its gate is dropped as soon as the walker reaches it, without waiting for the gate (an infeasible table's
  gates past the deadline must not hold the list; the rules can only give the same answer later).
- A dropped job's later entries are skipped (status 1), as before. Every shed record has status 2 in the trace; a
  `SHED table=... node=... class=... shed_jobs=... shed_protect=...` line per node follows each RESULT line
  (`shed_protect`: the jobs shed to protect a lower-class entry).
- A table planned within the cap runs exactly as before unless reality falls behind the plan: the rules only fire on
  lateness.

### 2.3b Deferral (vq-rt-gantt-hs, 2026-12-03; with shedding; on by default for `--platform vq` (Q576), `--defer 0` opts out)

A fixed-order list blocks on every entry's dependencies. When a sheddable entry (class >= 1, not a team entry) depends
in the same epoch on an entry of another list that has not finished (the VENTUNO command table: the parser's first call
waits on the ASR on the A78C; the ASR ran 778 ms against 529 ms planned and the NPU list stalled, shedding 11 protected
students as stale), the walker sets it aside instead of waiting. Before each later entry of the list, a set-aside entry
whose dependencies are done runs if its planned duration ends before that entry's gate (an idle gap); an entry that
depends on a set-aside one first runs the set-aside entries before it, in order. At the end of the list a set-aside
entry runs only if it can end before the table does (base + hyperperiod); otherwise it is shed (status 2, its job's
later entries skipped), so the next epoch's entries are never held behind it (board stress s2_late: a chain flushed
past the table end made 7 students stale).
The protect rule (latest start of a later lower-class entry, computed for the planned list position) does not apply to
a set-aside entry, which only runs in a gap that ends before the next gate; the deadline rule still does. A table whose
dependencies are on time runs exactly as before. `DEFER table=... deferred_entries=N` follows the SHED lines.
Host test: tests/host/test_defer.py.

### 2.3c Events (2026-12-03; with shedding)

Event work is one-shot work that is not released periodically: the ASR, the parser calls and the grounding pass of a
voice command. Nodes are event nodes by `--event NODE,...`, a models-file line `event NAME ...` (a table node name or
a model name), or by model kind (every `asr` model). Event work is never shed: periodic work keeps the shedding rules
of 2.3a.
- A non-team event entry is set aside (2.3b) when its dependency is not done or when running it now would push a later
  lower-class entry past its latest start; it runs in idle gaps that end before the next gate.
- At the end of its table, set-aside event work is carried over into the next tables of the run (FIFO per walker, ahead
  of the next table's set-aside entries) and runs in their gaps; a carried job in progress completes before another job
  of the same model starts (one arena per model); a carried entry does not hold the next table's switch wait; whatever
  is still carried at the end of the run runs then.
- Each event entry has a per-command deadline, `--event-deadline-ms` (default 5000) after its table epoch's base + its
  release (for a command table that starts at the end-of-utterance detection: 5 s from it). Event work not started by
  then fails explicitly: trace status 4 (distinct from a shed, 2), the table's later event work of that epoch fails too
  (one command per event-table epoch), the executor's `event_failed` hook hears of the command's first failure (the plan
  interpreter counts: `EVENTFAIL commands_failed=N`), and `EVENT table=... node=... failed_jobs=N` follows the SHED lines.
- A team event entry (e.g. the ASR on the A78C team) cannot be set aside; it is never shed, and fails explicitly when
  running it would push a later lower-class entry of its list past its latest start.
Host test: tests/host/test_events.py (a 7x late ASR: the parser chain carried into later tables completes, 0 students
shed or late; an ASR past a 50 ms deadline: the chain fails with status 4, nothing shed).

### 2.4 Tables

Text (Linux): MMTABLE 1/2/3, the legacy interpreter walker's format, unchanged:

```
MMTABLE 3
hyper_ms H epochs E warm W dur_s D
nodes N        node NAME MODEL PERIOD_MS DEADLINE_MS [LANE]                (LANE: version >= 2)
jobs J entries M
e ID NODE INST GROUP JOB U0 U1 START_MS DUR_MS REM_MS REL_MS DL_MS ROOT NCPU CPU... NPRED [PRED EOFF]... [IMPL]
lists L        l LABEL N ENTRY_ID...     (LABEL = hart, 32 + h = lane list of hart h; version >= 2 also reads 16 + h)
```

Zephyr: `tools/xw_table.py to-c T.txt --name NAME --out T.c` emits the same table as const arrays and one
`const xw_table_desc NAME`; `xw_table_bind()` takes either form, so validation is shared. No file I/O on Zephyr.

### 2.5 Zephyr / FireSim model storage (main-session input, 2026-12-01; design, not implemented)

The plan interpreter today freads `.plan / .wblob / .cblob`, makes one `aligned_alloc` per buffer tensor, and repacks weights at run
time per core kind (vlenb-dependent), one prepared copy per cluster. On Zephyr / FireSim the plan interpreter (if it is
used there, and for the codegen executor's generated models) should instead have:

- plan and blobs linked into the image (`.incbin` into a named section, or generated C arrays); no file system;
- one static arena per model with offline liveness planning (pack_ir.py / the codegen tool assigns offsets), instead
  of per-tensor malloc;
- weights pre-packed offline per target (one packed blob per core kind / vlenb), so there is no run-time prepare
  and no second prepared copy; `xw_exec.prepare` becomes a no-op on those targets.

The executor interface already allows this (prepare is optional, run takes model + unit range); the work is in
pack_ir.py / the interpreter's loader (an `mbpi_load_graph_mem` that binds pointers into linked blobs and an arena) and is listed
in MIGRATION.md.

### 2.6 Decisions [D] (decide-then-review)

- D1 Core in XPU-RT `runtime/walker/`, executors as XPU-RT sources compiled against a ModelBlaster checkout
  (`MB=`); no ModelBlaster change needed for the walker, because the interpreter already isolates it behind its mm entry and the team
  hooks.
- D2 Union semantics: the legacy interpreter walker at e108f141 (VENTUNO kinds, lanes re-slotted to 32 + h) + dc16 (MMTABLE 3, dc / args lines,
  --dc-mix, --poison). Same flags, defaults, file and line formats as the legacy interpreter walker, so existing scripts (mm_tools.py,
  vq_tools.py, analyze scripts) work unchanged.
- D3 Strict list order (no K1 run-ahead), the legacy interpreter walker's root gating (first group of a job) and margins (200 us). K1 / FireSim
  semantics differences are listed in section 1 and become migration reruns, not walker options.
- D4 Zephyr wait / wake = k_condvar parking lot (not k_futex: needs USERSPACE; not k_sem per entry).
- D5 Zephyr priority map level L -> `max(0, CONFIG_NUM_PREEMPT_PRIORITIES - 1 - L)` (walkers fifo, lanes fifo + boost,
  watchdog fifo + 10 keep their order).
- D6 Spike + pk: `--walker-inline 1` runs a one-walker table on the calling thread; multi-walker riscv64 runs are
  tested under qemu-riscv64 user mode (threads), as the legacy interpreter walker under pk cannot clone.
- D7 Records preallocated; trace / RESULT / MMSTAT formats identical to the legacy interpreter walker; Zephyr prints the CSV rows as
  `XWREC <table>,<row>` lines.

## 3. Test results (2026-12-01, garden, no boards)

| target | test | result |
| --- | --- | --- |
| host x86, pin e108f141 | the interpreter's tests_mm/test_walker_host.py (random list-scheduled tables, overload + shed, S8 lanes, A16a 16 + h lists) on canonical and on the legacy interpreter walker built from the same sources | both FAILS: none; same records, same shed counts (156/78/33 dropped); MMSTAT counters within noise |
| host x86, Q566 priority shedding (2026-12-02) | tests/host/test_shed.py (xwsynth spin models: protected student, navigation, support; perception planned at 1/1.6 of its cost, real U 1.22); test_walker_host overload with the new rules | student 0 shed / 0 misses vs 144/144 misses without shedding; support 100 % shed, navigation 50 %, no late completions; test_walker_host FAILS: none, the lowest-class node is now shed instead of finishing late (nc 39 dropped / 0 late vs 33 / 6) |
| host x86, dc16 | test_walker_host, test_dc_table_host, test_args_host (dronet plan), test_dc_mix_host (canonical vs the legacy interpreter walker as REF: every hand-off at 5 safe cuts byte-equal, flag-off refusals and model lines equal) | all OK on canonical and the legacy interpreter walker |
| host x86, pin | tests/host/test_parity_legacy.py: loco (ddpm, 926 units), dronet, mlp, synth; gated 6-epoch table with X team of 2 -> A team of 4 -> X solo job, X team of 4, A solo, S8 lane node, synth team; plus one-shot | 2 rounds: --dump outputs byte-identical, per-walker dispatch order identical, 0 order violations, 0 early releases, all status 0; MMMODEL / UNIT / ROWINV lines identical; gate lag median 0.0-0.1 us both, outliers (up to 1.3 ms) in both on the loaded unpinned host |
| riscv64 Spike build (no IME), Spike 1.1.1-dev + pk, zvl256b | one-walker gated table (dronet 3 groups, mlp, synth), `--walker-inline 1` | dumps byte-identical to `run` of the same binary; 0 order violations, 0 early releases (gate lag 0.2-0.4 us); the legacy interpreter walker under pk fails (futex / no clone), as before |
| riscv64 Spike build under qemu-riscv64 8.1.2 user (rv64gcv, vlen 256) | test_walker_host on canonical and the legacy interpreter walker; test_parity_legacy (dronet, mlp, synth) | both FAILS: none; parity OK (dumps byte-identical, order identical, 0 violations, 0 early) |
| host x86 + qemu-riscv64 + Spike, ModelBlaster plan-interp-rename 665e89a6 (renamed tree, off k3-kern-m5) | tests_mm walker / dc_table / args / dc_mix (canonical vs the interpreter's legacy walker as REF), parity (lane lists in the 16 + h form, which the m5-line legacy walker reads), qemu walker test, Spike one-walker table | all pass: dumps byte-identical, dispatch order identical, 0 order violations, 0 early releases |
| K3 board smoke (arbiter 1e0bec, 2026-12-01) | 3net cell table (1 warm + 10 measured epochs), legacy interpreter walker vs canonical walker built from the same interp-integration sources and kernels, 2 + 2 interleaved, FIFO 20 via k3_rt_run.sh | all 4 runs: 99/99 records, 0 order violations, 0 early releases, 0 misses; --dump outputs byte-identical (mlp_control, dronet, yolov8_nano); per-master-hart dispatch order identical; makespan median 10.053 / 10.052 ms legacy, 10.054 / 10.054 ms canonical |
| VENTUNO Q board smoke (arbiter 987f35) | board-native build of both walkers (NEON B/L + own-kernel htp + aocl + QNN); 3net A9 table with the HTP lane (hart 16, proxy CPU 7), 1 warm + 2 measured epochs, FIFO 20, 2 + 2 interleaved | all 4 runs: 306/306 records, 0 order violations, 0 early releases, 0 misses; 6 dumps (CPU and @H copies) byte-identical; per-master-hart order identical; makespan median 661.07 / 661.01 ms legacy, 660.98 / 661.00 ms canonical |
| K1 route (a) probe (arbiter 3ee54f) | K3 build of the interpreter + canonical walker on K1's X60 cores, X100 kernels, `run --check` | not correct as is: SIGBUS (misaligned) in im2col on both clusters, SIGILL in the IME linear on cores 4-7; only mlp_control_sf on cores 0-3 passes (0 mismatches) |
| K1 route (b), qemu-riscv64 user | codegen executor + the k1a27 3net static-walker build's objects (tools/xw_codegen_main.py), table from its schedule + program (tools/xw_codegen_ingest.py), vs that build's static walker binary | outputs identical (all 3 models), the same golden errors (dronet / yolov8 exact, mlp fp32 2.9e-6 in both), 0 order violations, per-master-hart order identical |
| K3 board full A/B (2026-12-01, 18 runs) | 3net, control_mix, tight_loop_hot cell tables (1 warm + 10 measured epochs), legacy vs canonical 3 + 3 interleaved, same sources and kernels, FIFO 20 via k3_rt_run.sh | every run complete (99 / 132 / 462 records); dumps byte-identical in all 18 runs; per-master-hart order identical; 0 order violations, 0 early releases, 0 misses in both; makespan 10.051-10.053 / 11.960-11.961 / 16.783-16.784 ms legacy vs 10.053 / 11.960-11.961 / 16.784 ms canonical |
| VENTUNO Q board full A/B (18 runs) | the same three cells' A9 tables (CPU harts 0/1/3 + HTP lane 16), 1 warm + 2 (3net, control_mix) or 10 (tight_loop_hot) measured epochs, 3 + 3 interleaved | every run complete; dumps byte-identical (6 / 6 / 10 files incl. the HTP-lane copies); per-master-hart order identical; 0 order violations, 0 early releases; makespan 660.96-661.01 / 426.82-426.90 / 17.02-17.05 ms legacy vs 660.98-661.03 / 426.84-426.91 / 17.02-17.05 ms canonical; misses 0 / 0 / 5-9 legacy vs 0 / 0 / 4-7 canonical |
| K1 board A/B, route (b), fixed (2026-12-01, 18 runs, warm epoch) | as below, with the drivers linked against the static walker build's own pool-enabled objects (the k1a27sh candidates' objects; the earlier drivers had linked the ROS 2 arm's serial yolov8 objects) | outputs and golden checks identical in all runs; 0 order violations (the static walker shows 6 on control_mix); measured-epoch order identical except hart 5 on control_mix (the static walker's run-ahead skips); makespan 110.14-110.15 / 74.02-74.03 / 16.88-16.90 ms legacy vs 110.15-110.16 / 74.03 / 16.90 ms canonical; misses 0 / 2-3 / 6 legacy vs 0 / 2 / 7-8 canonical |
| K1 board A/B, route (b), first rounds (superseded) | k1a27 3net / control_mix / tight_loop_hot static-walker builds: the static walker binary (warm-up pass, one cycle, SCHED_OTHER) vs the codegen-executor driver on the same objects and table | outputs identical in all runs (the same golden errors: dronet / yolov8 / s-variants exact, mlp fp32 4.8e-7); 0 order violations (the static walker shows 2-7 on control_mix); measured-epoch per-master-hart order identical on 3net and tight_loop_hot, one hart differs on control_mix (static walker run-ahead); makespan within 0.02-0.05 ms; but more misses with the canonical walker (3net 7 vs 0, control_mix 15 vs 2-3, tight_loop_hot 7-8 vs 6): single-hart dispatches cost the same in both, gang (multi-hart) dispatches take 2.2-2.3x longer in total: about two thirds of them run single-threaded under the canonical walker (18 forks per epoch for 57 pool-parallel gang dispatches on hart 0); open, see MIGRATION.md, K1 |
| riscv64 K3 build (SpacemiT gcc 14.3) | builds against the pin, vsros-a9-k3-dc16, k3-kern-m5 and plan-interp-rename (dc symbols resolve strongly on the k3_dconv-derived trees); no vector instructions in walker entry / walk / team code | builds; not run (no board time this round) |
| Zephyr 4.2.99 (FireSim's tree), qemu_riscv64/qemu_virt_riscv64/smp, 4 harts, SDK 1.0.0-beta1, qemu-system-riscv64 10.0.2 | tests/zephyr_app: synth static-cyclic (6 epochs), S8 lanes (MMTABLE 2), one-shot, codegen table (MMTABLE 3 impl alternating, toy generated models through the modelblaster_pool shim, teams of 2 and 4), refused bad-impl table; tables compiled in by `xw_table.py to-c` | XW_ZEPHYR_TEST PASS: 0 missing, 0 order violations, 0 early releases on all four tables (also re-checked host-side from XWREC lines), synth bad_items 0, codegen outputs equal to the serial recomputation, pool width = team width on every bind |

Notes: on Zephyr under TCG the lane table shows a few `lost_wake_suspects` (a 2 ms safety timeout that fired with
the need met). With priority lanes, the publisher can be preempted by the lane walker on its CPU between the stamp
and the wake, so the wake arrives late. Order is unaffected, and the counter does not tell late wakes from lost
ones. Before a board run: confirm with a FireSim or board trace that these are late wakes, not lost ones. The synth
gate lags on qemu are large because the synthetic work runs slower than its nominal durations under TCG (overload);
no root was released early.
