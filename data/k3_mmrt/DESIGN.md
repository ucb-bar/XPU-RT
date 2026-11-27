# Multi-model XPU-RT runtime on the SpacemiT K3 (navigation stacks): design

2026-11-27. Branches `k3-mm-runtime` in ModelBlaster (worktree /scratch2/dima/k3_mmrt/modelblaster, from
k3-stacks c6ecf8da) and XPU-RT (/scratch2/dima/k3_mmrt/XPU-RT, from k3-stacks 0a6b7cf). Closes the integration gaps
of tracker C373 found by the smoke runs in /scratch2/dima/k3_stacks.

## 1. Granularity: op groups

A dispatch is a **contiguous range of a node's job program**. A job program is the node's per-job work as a flat list
of steps: `RUN(graph, op i0..i1)` and host `GLUE` steps (input staging, the DDPM update of the locomotion student,
SmolVLA's prefix hand-over and Euler step). A group is a contiguous run of steps; a `RUN` step may be cut at any op
boundary that is safe (below). Groups of one job form a chain (group g depends on g-1).

- Op level (one dispatch per IR op) is too fine for the solver: 183-427 ops per graph, ~10^4 dispatches per
  hyperperiod for stack A. Node level (the smoke runs) gives the solver no preemption points: a 138-425 ms CLIPSeg
  job cannot fit between ViPlanner jobs, so the A100 cluster is either over-subscribed or idle in 68 ms holes.
- Groups target about 10-25 ms at 8 cores of the faster kind (ViPlanner 8, CLIPSeg 8, DA-V2 12; SmolVLA vision 3,
  prefix 3, one group per flow step). The locomotion student stays one group per job (14.5 ms, hard 20 ms deadline;
  cutting it adds hand-offs and no packing freedom). Cuts are placed by the board's per-op profile so that groups
  have about equal cost (not equal op counts).
- Every group is profiled at widths 1/2/4/8 on each core kind, warm and isolated (`k3ir mm --profile`), and exported as
  an XPU-RT dispatch graph (chain) plus `results.csv` per hw (ime_k3_x100 / ime_k3_a100) and topology, the tree the
  solver already reads (XPURT_GEN_ROOT). No solver change is needed for groups.

**Cross-kind groups.** A node's groups may land on both clusters (the solver decides). Packed weight layouts follow
the preparing cluster's vlenb, so each graph is prepared twice: one op array per kind, both sharing the graph's
tensors (activations hand over through shared memory). A cut is safe if no fused chain (fused attention: impl-2 ops
ending in the impl-3 head; row op + quantize: impl 4 + impl 2) of *either* copy spans it; the binary reports the
safe cut set and the exporter only cuts there. This also covers SmolVLA's two-cluster mode (gap 5): vision groups on
one cluster, prefix and flow steps on the other, as the solver places them; the node-level `--cpus2 --place-graphs`
mode of the k3ir driver is the same placement with a fixed choice.

## 2. Walker (k3ir `mm`, harness_k3ir/src/k3mm.c)

One process, one walker thread per used hart, each placed on its CPU first thing (a small non-vector trampoline calls
`mb_place_current_thread` before any frame with RVV spill slots exists; A100 threads register through
/proc/set_ai_thread). The ideas of the static walker (pipeline/generate_xpurt_main_static.py, S1-S7) are reused with
the program loaded from a table file instead of generated C (one binary serves every schedule and arm):

- **Per-hart const lists.** The exporter (`mm_export.py table`) turns a scheduled JSON into entries (node, instance,
  group, CPU set, table start, predicted duration, predecessors) and one list per hart in a global order key
  (virtual start = max(table start, predicted end of the predecessors), ties by a topological index). Every edge goes
  from a smaller to a larger key, so the static walker's deadlock-freedom argument applies unchanged: the unfinished
  entry with the smallest (epoch, key) is the head of each of its harts and all its predecessors are finished.
- **Edges.** Group chain within a job; job k+1's first group after job k's last group of the same node (one buffer
  set per node; also across the hyperperiod boundary, epoch offset 1). No data edges between nodes: a consumer uses
  the producer's latest finished output (as in the stack specs; path age is measured).
- **Gates.** A job's first group is released at its table start (time-triggered, epoch t0 + n H + start); interior
  groups run as soon as their predecessor is done and the hart reaches them (work-conserving; S4 monotonicity).
- **Gangs.** A group on w > 1 harts runs as a team: the lowest hart is the master, the others reach a helper item at
  the same list position, wait for the master to open the team and serve its fork-join calls until it closes.
  `k3_parallel` / `k3_pool_size` take the calling thread's current team (a thread-local hook in k3ir.c), so the
  unchanged kernels split over exactly the entry's harts. Static contiguous split (`--pool 1`, as every profile).
- **Progress and wakes.** Each entry has a done stamp (epoch + 1, monotone). A waiter registers its need in the
  producer entry's waiter mask and sleeps on its own futex word; the producer wakes only registered harts whose need
  its publish meets (register-then-recheck / publish-then-read-mask are seq_cst: no lost wake; a 2 ms safety timeout
  is counted if it ever fires with the need met).

### Wait primitive (SCHED_FIFO-safe)

Every wait is `bounded spin (MM_SPIN_US, default 20 us; fork-join waits in a team 50 us) -> futex wait` and every
gate is `clock_nanosleep(gate - 200 us) -> spin to the gate`. No loop spins without a bound, so a FIFO walker thread
never holds a core longer than one spin budget while it waits. One walker thread per core, so a waiter can never
starve the thread it waits for (the smoke runs' hang: k3ir pool workers and several processes per core). Watchdogs:
the main thread (not a walker) sleeps at FIFO priority walker + 10 until the run end + 5 s and `_exit`s the process
if the walk is not done; the run is wrapped in `timeout -s KILL` started at FIFO 99.

## 3. Overload handling (declared policy, gap 4)

`--shed 1` (policy `drop-doomed`): at every group boundary of a job (the master, after its predecessor is done, before
running), if `now + sum of predicted durations of the job's remaining groups > absolute deadline` the rest of the job
is dropped: its remaining entries are skipped (the team opens in skip mode, helpers return at once, progress is
published), its output is not updated, and the node's consumers keep the previous output. A dropped job is counted
as dropped, not as a completed miss (both reported; "missed or dropped" is the control-relevant count for the 50 Hz
student, whose dropped job is a missed tick). Every node uses the same rule; for the staleness-budgeted nodes
(ViPlanner, perception, SmolVLA) dropping a doomed job is what keeps their consumers' input age bounded, because the
next job starts from fresh input at its own release instead of after a backlog. Nothing is ever queued: each table
entry runs at most once per epoch, and a late worker skips doomed work and catches up. `--shed 0` keeps the smoke
runs' behaviour (every job runs, late, in order) for the comparison.

## 4. Interference model (gap 3)

Co-run slowdown on the K3 is large and mostly cross-cluster (smoke t_iso: student 14.5 ms alone on 4 X100, 15.4 with
CLIPSeg on the other 4 X100, 20.2 with ViPlanner on the A100 cluster). Model, measured by `k3ir mm --corun`:

    s(v, k, w | a, k_a, w_a) = 1 + sigma(v, k, w, rel) * pi(a, k_a) * (w_a / W_rel)

v = victim node at width w on kind k, a = aggressor node at width w_a on kind k_a; rel = same cluster (other cores)
or other cluster, W_rel = cores available to an aggressor in that relation (8 - w or 8). sigma = victim
sensitivity (measured: victim beside the reference aggressor ViPlanner on the full complement), pi = aggressor
pressure (measured: reference victim, the student at 4 cores, beside each aggressor; pi(ViPlanner) = 1). Validated
against a set of direct pair measurements (reported with the residuals); linear in the aggressor width by
assumption, checked at w_a = 4 vs 8 for the reference pair.

**Use in the solver: inflated costs by fixed point** (no solver change). Solve with isolated profiles; in the solved
table compute for every dispatch instance d the overlap-weighted factor f(d) = 1 + sum over concurrently placed
dispatches a of overlap(d, a) / dur(d) * (s(d | a) - 1); set the profile of (node, group, kind, width) to the
isolated value times the maximum f over its instances in the table (and keep at least the previous factor so that the
iteration is monotone); re-solve; stop when no factor changes by more than 2 % or after 4 rounds. Why this and not a
contention term in the decoder: the decoder (heft family) places one dispatch at a time and cannot know the later
co-runners, so a contention term would need a schedule-level model (CP-SAT with pairwise overlap variables: about
10^4 extra booleans per hyperperiod for these stacks). The fixed point prices interference with the co-runners the
solver actually chose, is conservative per (dispatch, placement) through the max, and keeps the solver code as is.

## 5. What is compared (board, 30 s runs, 3 runs per arm)

W-iso (walker, isolated profiles), W-int (walker, interference-aware profiles), each with shedding on and off; c1
(the hand partition, one k3ir process per node on its disjoint core block, FIFO release, nothing skipped: the smoke
runs' c1 arm); emu (the smoke runs' node-level table emulation, one process per (node, core set)). Stacks A, B, C2 at
the declared rates, and at pre-declared reduced rates (results/REDUCED_RATES.md, written before any arm runs).
Metrics as scripts/anarun.py of the smoke study: per node misses (end > nominal release + D), dropped jobs,
response p50/p99 of completed jobs, student start jitter and completion-interval sd, path age at student start (now -
start of the newest completed ViPlanner job), per-core utilisation (/proc/stat).

## 6. Changes after the first board sessions (2026-11-27)

- **Interference model, as fitted.** The rank-1 split with pi measured only on the reference victim under-predicted
  ViPlanner as a victim (the student presses little on another student but much on ViPlanner): held-out MAE 0.061,
  23/48 under by > 5 %. Final model: (a) a directly measured pair (victim model, kind, width bucket, aggressor model,
  kind, width) is used as is; (b) otherwise rank-1 with pi refitted as the median over every observation (both
  directions) of (s - 1) / (sigma * width ratio): residual MAE 0.025, max 0.10, 8/48 under by > 5 % (in-sample for
  pi). Fixed point: the round with the fewest solver window misses is kept (the monotone max can make later rounds
  worse); at most 4 rounds.
- **RT policy (Dima, 2026-11-27).** FIFO only for schedules / end-to-end runs, only through
  /root/dima_k3_watch/k3_rt_run.sh (RLIMIT_RTTIME: SIGXCPU after 200 ms of RT CPU without a blocking call, SIGKILL
  at 500 ms). Because RLIMIT_RTTIME counts compute, under --fifo every walker thread sleeps 1 us at an op or fork
  boundary once 50 ms have passed since it last blocked (`rt_breath`, --breath-ms), and threads raise their
  priority only after the models are prepared. The own chrt-99 watchdog is dropped (the launcher has the hard
  timeout). SCHED_OTHER is the default; FIFO arms run after the SCHED_OTHER arms.
- **Numerics (board, s3/s4).** Walker on 4 X100 = standalone k3ir on 4 X100, byte for byte, all five models.
  Groups alternating X100/A100: ViPlanner byte-equal; CLIPSeg, DA-V2, SmolVLA differ from either standalone
  reference by less than the two standalone kinds differ from each other (max error / max |output|: CLIPSeg 1.8-2.5 %
  vs 2.7 %, DA-V2 3.2-3.8 % vs 4.1 %, SmolVLA 1.1-1.2 % vs 1.9 %): the kinds' kernel numerics, not the walker.
