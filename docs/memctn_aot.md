# memctn-AOT: ahead-of-time inputs for the memory-contention model

memctn (`xpu-rt/memctn.py`, `xpu-rt/memctn_sched.py`; design in `data/xpurt_memctn/DESIGN.md`) models how much a
dispatch slows down when other dispatches press on the shared L2s and DRAM, and makes the list-scheduling decoder
and the schedule ranking contention-aware. Its parameter files have so far been fitted from walker traces of each
model. memctn-AOT produces the same parameter files before anything of the workload has run:

1. **Once per board** (`scripts/memctn_characterize.py`, `tools/memcontend/memcontend.c`): discover the L2
   topology from sysfs, sweep controlled victims (DRAM / L2 / L1 streaming) against aggressors that read, write or
   copy on the same L2, the other L2 of the same kind and the other kind, plus L2-resident aggressors and polling
   threads, and fit memctn's global constants: `kappa`, per kind `mu_unit` (DRAM victim), `mu_unit_l2` (L2 victim),
   `rho_l2`, `rho`, `lam_l2`, and per source kind `pi_w` (`cross` = 1 fixes the common scale). Output:
   `gen/hw_models/<target>/memctn_hw.json`, keyed by a hash of topology + machines and reused while it matches.
2. **Per workload** (`scripts/memctn_aot_params.py`, `xpu-rt/memctn_traffic.py`): from each dispatch's profiled op
   and shape, predict its real traffic: DRAM reads R (inputs, weights, re-reads of an input that overflows its L2
   share, write-allocate fills), DRAM writes W and L2 operand traffic Q (input swept once per output-channel
   block unless it fits L1). With the measured solo bandwidths these give its DRAM- and L2-bound fractions and
   its sensitivity `mu = mu_unit f_DRAM + mu_unit_l2 f_L2`. The file holds per (model, kind, group)
   `bytes_k`, `bytes_w_k`, `l2_mb_k`, `mu_g`, `pi = 1` and the board's `cpu_cluster` map; `memctn.py` uses those
   fields when present and is unchanged otherwise.
3. **Solve** as before: `XPURT_MEMCTN=<file> python scripts/run_xpurt_schedule.py --networks-json SPEC --solver heft_edf`.
4. **Check** (`scripts/memctn_validate.py`): integrate the model's slowdown over every dispatch's measured interval
   from its real co-runners (and any memcontend aggressors, `aggressors.json`), and compare predicted and measured
   *changes* between a baseline and a contended run, op by op.

## K3 (SpacemiT K3, 2026-11-29)

```bash
python scripts/memctn_characterize.py --spec data/toplevel/networks_k3_mlp1600_dronet480_yolo64_singletons.json
python scripts/memctn_aot_params.py --spec data/toplevel/networks_k3_mlp1600_dronet480_yolo64_singletons_mbmain.json
```

- 412 sweep runs, ~4 min, board locked. Victims run in one process per CPU with interleaved solo runs, because
  A100 DRAM bandwidth changes with physical page placement from process to process (0.10-0.19 ns/B on CPU 8).
  Solo spread after that: <= 1 % X100, 2-13 % A100. Fit: median relative error 11 %, p90 46 % (saturated cases).
- Fitted with a knee: `kappa` 26.2 GB/s (DRAM saturation is reached in the sweeps, so the knee is identified);
  `rho_l2` 2.2 (X100) / 0.92 (A100); `rho` 0.65 / 0.87; `pi_w` 0.53 / 0.60; `lam_l2` 0.55 / 0.30. The file memctn
  reads uses the curve's initial slope (`curve: linearized`, `kappa` -> inf, `kappa_fitted` kept): see below.
- Controls: threads polling shared flags (the walker's idle workers) +1 % X100, +3 % A100; register-only compute
  next to 15 streaming cores: 0 %.
- A100 threads register in `/proc/set_ai_thread` before they can be pinned to CPUs 8-15; a thread that pins
  itself there cannot create threads pinned to the X100s, so memcontend creates every pinned thread from an
  unpinned main thread. Only `cycles` and `instructions` count on this kernel (no cache-miss events), so traffic
  is predicted and validated through timing.
- Solving the 3-model workload with `heft_edf` and the AOT file gives the same makespan and 0 predicted misses;
  the contention-aware decode takes ~300 s against 14 s without it (1,950 single-op dispatches).

## Validation on real kernels (K3, 2026-11-29)

`scripts/k3_walker_feedback/run_memctn_corun.sh`: the dronet-only and yolov8_nano-only walker schedules
(ModelBlaster c1315f8) run alone (3 runs each) and next to memcontend aggressors on the cores they leave free;
`scripts/memctn_validate.py` compares the predicted and measured change of every op's duration (same op, same
hart, contended run / median of the alone runs). 882 ops over 12 conditions; data: `data/memctn_aot/corun_validation_k3.json`.

| parameter file | per-op MAE | bias | r |
|---|---|---|---|
| **memctn-AOT, real traffic, linearized curve (default)** | **0.163** | **-0.01** | 0.48 |
| compulsory bytes, linearized curve | 0.182 | -0.06 | 0.40 |
| no contention model (change = 1) | 0.225 | -0.22 | - |
| real traffic, fitted knee kept | 0.557 | +0.51 | 0.64 |
| real traffic, linear fit to <= 4 aggressors | 0.351 | +0.25 | 0.37 |

| condition | measured | real traffic | compulsory |
|---|---|---|---|
| dronet, X100 same L2 (2 readers) | 1.14 | 1.20 | 1.13 |
| dronet, X100 other L2 (4 readers) | 1.06 | 1.14 | 1.07 |
| dronet, A100 other cluster (4 readers) | 1.14 | 1.11 | 1.06 |
| dronet, A100 other cluster (4 writers) | 1.11 | 1.19 | 1.10 |
| dronet, A100 same L2 (3 readers) | 1.17 | 1.09 | 1.05 |
| dronet, 13 readers | 1.72 | 1.40 | 1.19 |
| dronet, L2-resident readers on both L2s | 1.22 | 1.25 | 1.00 |
| yolov8_nano, X100 same L2 | 1.07 | 1.36 | 1.34 |
| yolov8_nano, X100 other L2 | 1.04 | 1.19 | 1.17 |
| yolov8_nano, A100 other cluster | 1.07 | 1.12 | 1.09 |
| yolov8_nano, 9 readers | 1.36 | 1.49 | 1.38 |
| yolov8_nano, L2-resident readers | 1.07 | 1.04 | 1.00 |

- The knee fitted on the sweeps sits at DRAM saturation, which real kernels next to each other do not reach;
  kept, it over-predicts every co-run. Fitting with the knee (so the saturated sweeps are absorbed by the
  curvature) and using the initial slope is the best of the variants; a linear fit lets the saturated sweeps
  inflate the couplings (X100 `rho_l2` 7.8-11.9). memctn's own trace fits ran `kappa` to its bound for the same
  reason.
- Real traffic beats compulsory bytes mainly through the L2 term (L2-resident aggressors: 1.25 vs 1.00 predicted,
  1.22 measured). Remaining error: same-L2 X100 sharing for yolov8_nano is over-predicted (1.36 vs 1.07).
- On the 3-model walker itself (alone vs together) the measured changes (+1.5 % yolo, +5 % dronet) are below the
  per-op noise, so those runs cannot rank the models.

## Solver comparison

**ModelBlaster 3-model workload on the K3** (`networks_k3_mlp1600_dronet480_yolo64_singletons_mbmain.json`,
board runs, 2 each, all bit-exact; misses out of 100 / 30 / 4):

| solver | solve | misses mlp / dronet / yolo | median actual - predicted |
|---|---|---|---|
| greedy | 13 s | 77-79 / 19-22 / 0 | +1.9-2.1 ms |
| heft_edf | 14 s | 76-82 / 20-21 / 0 | +1.9-2.0 ms |
| heft_edf + memctn-AOT | 304 s | 76-87 / 21-24 / 0 | +1.7-3.2 ms |
| CP-SAT cold | 107 s | 97-98 / 28-29 / 4 | +10.0-10.4 ms |
| CP-SAT warm-best (`XPURT_CPSAT_WARM=best`) | 112 s | 78-79 / 20-21 / 0 | +2.0-2.2 ms |
| greedy + calibrated feedback (same build) | 13 s / round | 0 / 0-1 / 0 | ~0 |

CP-SAT proves the makespan optimum (cold and warm-best alike) and the cold optimum is the worst table on the
board: makespan has many optimal tables and nothing prefers the ones with slack where the 50 Hz networks need it.
Contention between these networks is small (+1.5-5 %); the misses come from mlp_control / dronet queueing behind
yolov8_nano on shared harts, which only calibrated feedback removes (scripts/k3_walker_feedback/README.md).

**Dima's K3 stacks** (`data/k3_mmrt/specs`, profiles `data/k3_mmkopt/gen_iso`; `scripts/memctn_solver_compare.sh`),
predicted by memctn re-timing with the board-fitted `mcm_params_v2.json` (4 hyperperiods, shedding on), worst
node's missed-or-dropped %; data: `data/memctn_aot/stacks_solver_compare_retime.json`. Predictions, not board runs.

| stack | greedy | heft_edf | heft_edf + memctn | CP-SAT cold | CP-SAT warm-best | auto + price auto |
|---|---|---|---|---|---|---|
| A declared | 12 (loco) | **0** | **0** | 18 (loco) | 12 (loco) | 40 (viplanner) |
| B declared | 10 (loco) | **0** | **0** | 12 (loco) | 10 (loco) | 20 (viplanner) |
| C2 declared | 100 (da2) | 100 (da2) | 100 (da2) | 80 (viplanner) | 100 (viplanner) | **60** (viplanner) |
| A reduced | **0** | **0** | **0** | 2 | **0** | **0** |
| B reduced | 2 | **0** | **0** | 18 (loco) | 2 | 6 (loco) |
| C2 reduced | 4 (loco) | **0** | **0** | 14 (loco) | 4 (loco) | 16 (loco) |
| solve time | ~2 s | ~2.5 s | 3-6 s | 6-22 s | 6-24 s | ~2.5 s |

C2 at the declared rates is infeasible for every solver (DA-V2 dropped), as on the board.

## Producer-aware reads

An op's activation input is read from the L2 instead of DRAM when its producer ran on one of the op's L2 clusters
and less than the cluster's L2 share (`l2_share` x its size) streamed through that cluster between the producer's
end and the op's start. The parameter file carries, per op, the input MB (`in_mb_k`) and the DRAM / L2 time
fractions (`f_k`), plus the per-kind unit sensitivities and bandwidths; `MemModel.demand(..., local=f)` moves
f x input MB from the DRAM pressure p to the L2 intensity q and re-splits the sensitivity. The decoder family, the
greedy list schedulers and `retime` compute f from where each in-job producer was placed (eviction judged from the
committed traffic); `memctn_validate.py` from where it ran in the trace. Files without these fields (Dima's
trace-fitted ones) behave as before.

Co-run validation (882 ops): per-op MAE 0.163 -> 0.160 (bias -0.012 -> -0.021). It helps where the model
over-predicted (yolov8_nano next to other-L2 X100 readers: 0.133 -> 0.123) and slightly hurts dronet cases that
were already under-predicted (13 readers: 0.734 -> 0.758). The effect is small on the X100, whose L2 and DRAM unit
sensitivities are nearly equal (0.024 vs 0.023); on the A100 they differ 20x. heft_edf + memctn on the 1,950-
dispatch table: 47 s -> 52 s.

## Assumptions

- Inputs start in DRAM unless the producer ran on the same L2 cluster and was not evicted (above); weights are
  read from DRAM every instance.
- An op can count on `--l2-share` (default 0.5) of its L2.
- `hardware.memory.oc_tile` output channels per pass over the input (default 16, per kind); per-kernel tiling is
  not modelled.

## Using the model in the solvers

**Retime ranking for any portfolio** (`--solver auto --rank retime [--candidates ...]`, `xpu-rt/retime_rank.py`).
Each candidate's table is re-timed with the walker's semantics (memctn_sched.retime: per-core order, time-gated
roots, work-conserving chains, shedding) under the memctn file if `XPURT_MEMCTN` is set (its tail allowances), or
contention-free with every dispatch at `--rank-stress` (default 1.2) x its planned duration; candidates rank by
(missed-or-dropped instances, worst lateness / window), then by the planned figures. `--candidates` takes any
solvers, with `cpsat:cold` / `cpsat:warmbest` as variants; a candidate that fails (e.g. CP-SAT UNKNOWN at its cap)
is left out instead of aborting the run.

- Dima's stack A declared (memctn v2 file): the planned figures cannot separate the candidates (0 window misses,
  985.43 ms each); re-timed, heft_edf 4, greedy / greedy_reserved / CP-SAT warm-best 28, heft 32, CP-SAT cold 40
  missed-or-dropped instances -> heft_edf, the solver that predicts 0 % on 5 of 6 stacks.
- ModelBlaster 3-model workload (no memctn file, stress 1.2): selects heft (re-timed 4); on the board heft misses
  81 / 21 / 0 (2 runs), the same band as greedy, heft_edf and CP-SAT warm-best (76-82). The re-timer ranks CP-SAT
  cold second (22) although it is the worst table on the board (97-98): memctn_sched.retime models the k3ir mm
  walker (shedding, per-core order by planned start), not ModelBlaster's walker. For ModelBlaster tables the
  ranking should replay with `xpu-rt/walker_sim.py` (validated against that walker) instead.

**Contention-aware greedy list schedulers** (`greedy`, `greedy_periodic`, `greedy_reserved` with `XPURT_MEMCTN`):
the decoder family's Ledger in `_schedule_loop`. Each probed placement is stretched through the committed load,
ranked by stretched completion + `mem_lambda` x harm, and committed with its stretched duration (successors wait
for it). Without a memctn file the schedules are byte-identical to before. Dima's stacks, memctn v2 file, re-timed
missed-or-dropped % of the worst node (same for all three greedy variants unless noted):

| stack | memctn off | memctn on | solve time |
|---|---|---|---|
| A declared | loco 12 | **0** | 2.3 -> 2.5 s |
| B declared | loco 10 | **loco 2** | 2.1 -> 2.5 s |
| C2 declared (infeasible) | da2 100, loco 32 | da2 100, loco 42-44, viplanner 40-60 | 2 -> 2.5 s |
| A reduced | 0 | 0 | |
| B reduced | loco 2 | **0** | |
| C2 reduced | loco 4 | loco 4 | |

Contention-aware greedy matches heft_edf on A and B; on the infeasible C2 declared it shifts misses onto
ViPlanner. Predictions with Dima's board-fitted file, not board runs.
