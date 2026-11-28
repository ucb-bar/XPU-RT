# A shared-memory contention abstraction for XPU-RT (xpurt_memctn): design

2026-11-27. Code: XPU-RT branch `xpurt-memctn` (worktree /scratch2/dima/xpurt_memctn/XPU-RT, off k3-mm-kernopt
dc0215a, itself the clean tree k3-models-sched-fixes 4a86c2b + the K3 multi-model data and the CP-SAT hint fix).
Survey: SURVEY.md. Evaluation plan (pre-declared): PLAN.md. Results: results/RESULTS.md.

## 1. What has to be modelled (first principles, K3 facts)

A dispatch is an op group (10-25 ms) of one model on a gang of 1/2/4/8 cores of one kind. While it runs it issues
misses past its L2 to one shared memory path (no L3, one DRAM; 4 MB L2 per X100 cluster of 4 cores, 1 MB per
A100 cluster). Its slowdown under co-runners is the part of its time that waits on that path, stretched by the
extra queueing the co-runners' traffic causes. Three facts shape the model:

- The slowdown is large although the average traffic is low (ViPlanner 8 A100 ~6.5 GB/s of ~21 GB/s), so the
  quantity that matters is the co-runners' traffic *while they overlap*, and which side the arbitration favours,
  not average saturation (SURVEY.md takeaway 3; Valsan 2016 and Bechtel 2019 on miss/write-back buffers).
- It is asymmetric by kind: X100 victims next to A100 aggressors +40-87 %, the reverse +10-27 %. The k3_hwchar
  stream probe (results/raw/stream.csv, read-only use) shows the same arbitration: 4 X100 + 4 A100 cores reading
  together get 1.66 GB/s on the slowest (X100) core and 3.12 GB/s on the fastest (A100) core; one A100 cluster
  alone draws 15.5 GB/s, one X100 cluster 10.8 GB/s.
- It depends on the phase: ViPlanner's im2col / relu / add ops stream at 19-21 GB/s for a few ms, its IME GEMMs
  far less (roofline_vipl_8A_v6.md). Op groups are the dispatch unit, so the phase resolution available to a
  static table is the group: compulsory bytes per group vary 2-3x inside a model (work/group_bytes.json).

A rank-1 victim x aggressor product (the k3_mmkopt model) cannot carry the kind asymmetry together with the
same-kind numbers (SURVEY.md takeaway 2), has no width-1/2 and no same-L2 entries, and is applied through a fixed
point that the solver does not see. The fixed point oscillated (residual 19-30 %) because the solver flips between
a cluster-per-node partition and cross-cluster placements: the costs it is handed belong to the previous
schedule's co-runners, not to the one it is building.

## 2. The abstraction: resource model separate from the solvers

```
            calibration (traces, roofline bytes)                    solvers / run time
 +-----------------------------------------------+     +-------------------------------------------------------+
 | memctn.MemModel   (xpu-rt/memctn.py)          |     | memctn_sched.MemContext: op x combination -> Demand   |
 |  demand(model, group, kind, cpus, T) -> Demand|<----|  Ledger   (list scheduling: stretch / harm / commit)   |
 |  coupling(v, a), slowdown_at(v, load), tail   |     |  retime   (fluid re-timing of a table, walker rules)   |
 +-----------------------------------------------+     |  CP-SAT   (design only, s5)                            |
                                                       +-------------------------------------------------------+
```

**Demand of a dispatch** d (model m, group g, kind k, gang C, isolated duration T_d):
- pressure p_d = pi[m][k] * B[m][g] / T_d (GB/s-equivalent). B = compulsory bytes of the group (roofline
  accounting of k3_kernopt3/scripts/roofline.py per op, summed over the group), so a faster placement of the same
  group presses harder (same bytes in less time); pi = fitted share of compulsory bytes that reaches the shared
  path (L2 reuse, prefetch, write-back).
- sensitivity mu_d = mu[m][k + width bucket 4|8] (fitted).
- kind and the set of L2 clusters it touches (cpu // 4).

**Shared resource.** One memory path with kind- and cluster-dependent coupling. The load victim v sees from the
set R of dispatches running with it is L_v = sum_a c(v, a) p_a with c = 1 across kinds, rho[k] same kind on the
other L2 cluster, rho_l2[k] same kind sharing an L2 cluster (L2 capacity contention folds into this term).
Slowdown (time dilation) s_v = 1 + mu_v phi(L_v), phi(L) = L / (1 - L / kappa) (queueing knee; linear beyond
0.8 kappa), s_v <= smax. A dispatch progresses at rate 1 / s_v(t), so its duration under contention solves
integral dt / s_v(t) = T_v: the cost is time-varying and follows the co-runners phase by phase.

**Tail allowance** tail[m][k]: p95 of measured / predicted dispatch duration on the board (run-to-run variation
the mean model leaves out); used only to rank schedules, never to set planned durations.

Parameter count: 5 global (kappa, rho, rho_l2 per kind) + 10 pi + 20 mu, against the current model's 30 sigma +
10 pi + a pair table. Everything is in one JSON file (work/mcm_params.json) that XPU-RT reads through XPURT_MEMCTN
or workload.memctn_params; with neither set every solver path is the earlier one bit for bit.

Why this family (SURVEY.md s5, s7): it is the Bubble-Up sensitivity / pressure split with a load curve in the
PCCS style instead of a constant coefficient, the closest prior work for DNN layers on SoCs (HaX-CoNN encodes
PCCS in a solver); pressure from bytes per group is the roofline / Gables quantity, made phase-resolved by the
op groups; the coupling matrix is the minimal extension that carries the measured kind asymmetry.

## 3. List scheduling (heft / heft_edf decoder): time-varying effective cost

The serial schedule-generation decoder places one dispatch at a time. With the model on, a `Ledger` holds the
committed dispatches (interval, Demand). For a candidate (op i, combination c):
1. `start` = earliest insertion slot for the isolated duration;
2. `stretch`: integrate i's progress through the committed load from `start` (piecewise constant between the
   committed intervals' ends); if the stretched duration no longer fits the gap, re-slot (at most 3 times);
3. `harm`: first-order extra time i would add to the committed dispatches it overlaps,
   sum_j overlap(i, j) (s_j(c(j, i) p_i) - 1);
4. score = finish + core-time price term + lambda * harm;
5. phase alignment: for a job's first dispatch (the walker gates it at its table start), the candidate starts at
   the ends of the committed dispatches it would hurt are also tried (at most 3), kept if better by the same
   score and still inside the window. Interior dispatches are not delayed: the walker runs them work-conserving,
   so a delay there would not be enforced.
Cost per candidate: O(number of committed dispatches overlapping it), no change in the decoder's complexity class.

The one-sided stretch is exact for the committed side only; the committed dispatches are not re-timed during the
decode. The second half of the integration closes that gap:

**Ranking by fluid re-timing.** heft_edf already enumerates laxity gates (and the core-time price levels); with
the model on it also enumerates lambda in {0, 0.5, 1, 2} and ranks every decode by `retime`: the table re-timed
under the model with the walker's semantics (per-hart order by the walker's order key, gangs, time-triggered job
roots, work-conserving chains, instance k before k+1 of a node, drop-doomed shedding with the decode's own
durations as the planned ones), two hyperperiods, every dispatch at its tail allowance. Key: (missed-or-dropped
periodic instances, worst lateness relative to the window). The price-level stage counts misses the same way.
A solve of one stack takes 3-9 s (vs ~2 s before), no fixed point, deterministic.

**Planned durations.** The chosen schedule is re-timed once more (nominal) and its dispatch durations are replaced
by the re-timed ones (scripts/memctn_retime.py --out). The walker's shed test and its per-hart order key use
these, so a contention-stretched job is dropped when it is truly doomed, not when the isolated profile says so.

## 4. Walker (run time)

No walker change is needed for the prototype: table start gates of job roots carry the phase alignment chosen in
s3, and the planned durations carry the contention. Options, not built:
- PREM-style gates on interior dispatches: the table's `root` flag gates any entry at its start, so the exporter
  could gate a memory-heavy group to keep it out of a sensitive victim's window (no walker code change).
- MemGuard / MemPol-style regulation of the best-effort side to the pressure the schedule assumed needs PMU miss
  counters with overflow interrupts (or RISC-V Ssqosid / CBQRI QoS) on the K3; whether it has either is open.
- The unused TCM (3 MB) and AI DMA are the natural PREM load-phase path for A100 groups (k3_hwchar stopped before
  driving the AI DMA: results/hwchar_aidma.md).

## 5. CP-SAT (designed, not built)

Two encodings, both with the same Demand:
- Capacity form (recommended first; SURVEY.md takeaway 4): per memory view (X victims, A victims) a cumulative
  constraint over the dispatches' optional intervals with demand round(c(view, kind) p_d) and capacity B_view;
  every dispatch is costed at its slowdown at the cap, T_d s_d(B_view - own term). One solve per cap level from a
  small set (as the price levels), the winner by `retime`. Exact within the cap, pessimistic below it; the cap
  is the pessimism knob. This is MemGuard's budget moved into the planner.
- Mode form (exact for pairs): per dispatch a small set of contention modes (optional intervals with durations at
  load levels), tied to overlap literals with the dispatches of the other clusters and a calibrated table via
  AddElement. With 4 L2 clusters and ~10^2 dispatches per hyperperiod the overlap literals are ~10^3-10^4,
  the reason the k3_mmrt design avoided it; feasible but slower.
In both, the final timing is the `retime` of the solution, as for the list schedulers.

## 6. Calibration

From measurements only, all already on disk except where noted:
- B[m][g]: compulsory bytes per group from the plans (scripts/group_bytes.py). No board time.
- pi, mu, rho, rho_l2, kappa: robust least squares (soft-L1) on dispatch instances with their measured co-runner
  intervals, residual = measured / isolated duration minus the model's harmonic time average
  d / sum(dt / s(t)) over the instance's co-runner segments (scripts/fit.py). Sources: the 44 k3_mmkopt co-run
  traces (per group, both chains) and the 108 k3_mmkopt walker board runs (multi-aggressor overlaps, widths 1-8,
  same-L2 sharing). Every (trace, victim cell) weighs the same; pi has a weak prior at 1.
- tail: p95 of measured / predicted on the walker runs (scripts/tails.py).
Microbenchmarks that would identify the curve further (pre-listed, not run because the walker traces already
identify the parameters the stacks use): triple co-runs (two aggressor clusters at once), width-2 pairs inside one
L2 cluster, a tunable-intensity streaming aggressor (Bubble-Up sweep) per aggressor kind and access pattern
(read / write), from the k3_hwchar stream probes when they are extended to co-runs.

## 7. Assumptions and what the model cannot capture

- Pressure is constant over a group (no sub-group phases) and uses the isolated duration (a stretched dispatch
  presses at the same rate); the group is the phase resolution.
- Superposition: loads add before the curve. The fitted kappa runs to its bound (200 GB/s), i.e. no knee is
  identified within the observed loads; the curve is effectively linear on these stacks, and saturation beyond
  them is extrapolated.
- One memory path: DRAM bank / row-buffer conflicts, the interconnect and the controllers' queues are not
  separated; their effect is in the coupling and mu. Arbitration asymmetry is carried by mu per kind and the
  coupling, not by a mechanism.
- Width buckets 4 / 8 for sensitivity (widths 1-2 share the 4 bucket).
- The mean model under-predicts the tail (loco p99 board vs re-timed 1.5-4 ms); the tail allowance covers it in
  the ranking, but planned durations are means.
- Gang synchronisation, cache-cold starts after another model's group, OS noise and DVFS (governor userspace,
  fixed 2.2 / 1.8 GHz on the board) are not modelled; the first two are partly absorbed by the fit on walker
  traces.
- The calibration is K3-specific and model-specific (pi, mu per model); a new model needs its bytes per group
  (free) and either a few co-runs or a walker run to fit its pi and mu.

## 8. Revisions from the k3_hwchar characterisation (interim results received during this study)

The board campaign of PLAN.md ran with the frozen v1 parameters (work/mcm_params.json). The k3_hwchar results
that arrived during it were folded into the abstraction as follows (code: XPU-RT dab49e6; offline evaluation:
results/RESULTS.md section 2).

| k3_hwchar finding | consequence in the model | identifiable from existing traces? |
|---|---|---|
| shared L2 per cluster is bandwidth-limited (~42 GB/s per X100 cluster at 4 IME cores); same-cluster L2 readers slow an L1-resident A100 IME loop +143 % | second resource: `Demand.q` = GMAC of the group / T (operand streaming through L2); a co-runner sharing the L2 cluster adds `lam_l2[kind] * q` to the victim's load (`MemModel.contrib`) | X side yes (lam_l2[X] ~ 0.03 in every leave-one-stack-out fold); A side no (0-0.2 across folds) |
| A100 DRAM *read* streams are the dominant aggressor; A100 write streams cost nothing measurable | optional `bytes_w` / `pi_w`: reads and writes weigh separately; v2 parameters = reads only (`pi_w = 0`) | free `pi_w` unstable across folds (0.2-1.8); fixed at 0 (hwchar prior) it lowers the held-out error slightly (C2 job MAE 0.051 -> 0.044, max 0.19 -> 0.15) |
| X100 traffic does not slow A100 work; the other A100 cluster's reads slow A100 L2-resident work ~4.3x; the other X100 cluster costs X100 work ~7 % | `cross[kind]`: the coupling of a victim to the other kind is a parameter (default 1); rho per kind already carries the same-kind other-cluster term (fitted rho_X 0.2-0.3, i.e. weak, as measured) | no: A-victim cross vs same-kind coupling trade off against the small A-victim mu (cross_A 0.04-4.3 across folds, same held-out error) |
| slowdown lasts as long as each burst and leaves no state (<= 50 % duty: median unchanged, p99 grows) | matches the model's form: memoryless time dilation integrated over overlap time; the sub-group duty cycle is inside the fitted per-group pressure (pi) and the tail allowance | - |
| A100 streams with a large distinct footprint (>= ~16 MB total) evict X100 L2-resident lines (inferred inclusive directory / snoop filter of ~8-16 MB); X100 streams never evict A100 lines | not in the model (see below) | - |

**Footprint / eviction (designed, not built).** Every A100 op group of these stacks streams 50-180 MB of
compulsory traffic (work/group_bytes.json), far above the inferred directory size, so while an A100 group
overlaps an X100 victim the eviction is continuous and appears as a rate effect, which the overlap model already
fits. What it misses is the state left behind: a victim that starts after a large A100 stream ended re-fetches
its L2-resident working set once. Extension: per X100 L2 cluster an "evicted" flag, set when an A100 dispatch
with distinct footprint > F_dir runs (from any start since the cluster's last X100 dispatch) and cleared when
an X100 dispatch starts on that cluster, which pays a one-time refill W_v / BW_X (W_v = min(its own footprint,
L2 share)). In `retime` and the `Ledger` this is an additive cost at dispatch start (O(1)). Calibration needs
F_dir and the refill time per victim from the hwchar eviction probes (e4x2). The scheduling levers it adds
(bounding the A100 streaming footprint per X100 window, tiling for reuse instead of streaming) are compiler /
kernel levers more than table levers. The table lever (ordering A100 read-heavy groups away from hard X100
windows) is what the harm term and root phase alignment of section 3 already do.

**Calibration this implies.** The read/write, source-kind and same-cluster terms are not separable in walker
traces, because the stacks' groups have similar read/write mixes and the A100 victims are weakly sensitive.
They need controlled aggressors: per victim kind, sweeps against read-only and write-only streams from each
cluster (same L2 cluster, other cluster of the same kind, other kind), at 2-3 intensities, plus the eviction
footprint threshold. This is the hwchar probe set extended to the study's victims (one op group per model).
