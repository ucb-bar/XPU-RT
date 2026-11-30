# xpurt_memctn: results (2026-11-27)

Design: ../DESIGN.md. Pre-declared plan: ../PLAN.md. Board table: board_table.md. Code: XPU-RT `xpurt-memctn`
8714e91 (board model) and dab49e6 (extensions after the k3_hwchar notes).

## 1. Board: schedule quality (PLAN.md arms; 3 x 30 s runs per arm, interleaved; all 48 runs rc 0, idle checks OK)

Median over runs of each node's missed-or-dropped % (student = loco, 50 Hz, 20 ms deadline):

| spec | W-mc (new) | W-int rerun (fixed point) | c1 hand rerun | decision vs W-int / vs c1 |
|---|---|---|---|---|
| A declared | all 0; loco p99 16.4, vipl p99 132 ms | loco 21.5 (p99 21.9) | loco 5.2 (p99 34.4) | WIN / WIN |
| B declared | loco 0.0 (one run 0.07); p99 13.7 | loco 11.0 (p99 25.6) | loco 0.5 (p99 17.9) | WIN / WIN |
| C2 declared | loco 5.7, vipl 40, clip 0, da2 100 | loco 40, vipl 60, clip 100, da2 100 | - | TIE (worst node 100 vs 100) |
| A reduced | all 0 | all 0 | loco 1.7 | TIE / WIN |
| B reduced | all 0 | all 0 | loco 0.2 | TIE / TIE |
| C2 reduced | all 0 | loco 4.0 | - | WIN |

- First arm with 0 % missed or dropped on every node at the declared rates of stacks A and B (B: 0.07 % in one
  of the three runs, the student, 1 job). Response p99 of every node drops or holds at those rates, except
  CLIPSeg on A (299 -> 387 ms, inside its 500 ms deadline) and DA-V2 on C2 reduced (571 -> 858 ms, inside its
  window). Path age p99: A 360 -> 314 ms, B 360 -> 354 ms, C2r 686 -> 613 ms.
- C2 declared stays infeasible (DA-V2 dropped in every arm), but W-mc keeps CLIPSeg (100 -> 0 %) and most of the
  student (40 -> 5.7 %).
- The schedules the solver picks: A and B declared put the student on all 8 X100 cores (5.4 ms isolated) and
  time-share the X100 cluster with ViPlanner groups between student jobs, the A100 cluster running ViPlanner /
  CLIPSeg / SmolVLA at width 8. The fixed point put the student on X100 0-1 at 12.5 ms isolated, ~20 ms planned.
- Drift: the W-int rerun is worse than the same table on 2026-11-27 afternoon (A: student 1.8 -> 21.5 %, B 4.4
  -> 11.0 %, C2r 2.3 -> 4.0 %); the same binary, models, tables (sha256 equal), governor and clocks, similar
  temperatures; c1 reproduced (5.5 -> 5.2 %). The fixed point's student job sits at its deadline (planned 19.8 ms
  of 20 ms; board p99 20.1 -> 21.9 ms), so a ~9 % slower board state moves a fifth of its jobs past it. The W-mc
  tables keep 3-6 ms of student slack at p99. The comparison is between arms interleaved in one session.

## 2. Prediction error

### 2a. Co-run pairs, leave one trace out (44 traces, 88 directed observations, job level; loo_co.json)
| model | n | MAE | max | bias | under by > 5 % |
|---|---|---|---|---|---|
| MCM (co-runs only) | 88 | 0.034 | 0.36 | -0.002 | 9 |
| current rank-1 refit without the trace | 88 | 0.117 | 0.86 | -0.091 | 35 |
| (on the 59 the current model can predict at all) MCM / current | 59 | 0.028 / 0.034 | 0.18 / 0.18 | | 4 / 6 |
| isolated profiles | 88 | 0.237 | | | 88 |
The rank-1 model has one observation per sigma: holding out a sensitivity trace leaves it nothing to predict
with (29 of 88). The MCM predicts them from the same victim's other traces and the pressure terms.

### 2b. Board walker traces, leave one stack out (train on co-runs + the other two stacks' walker runs; lsso*.json)
Entry level (every dispatch instance: MAE of measured / isolated) and job level (median per run and node):
| held-out stack | MCM entry | current entry | MCM job MAE / max | current job MAE / max | isolated job MAE |
|---|---|---|---|---|---|
| A | 0.058 | 0.072 | 0.018 / 0.065 | 0.031 / 0.106 | 0.126 |
| B | 0.050 | 0.059 | 0.020 / 0.070 | 0.026 / 0.100 | 0.123 |
| C2 | 0.088 | 0.091 | 0.051 / 0.189 | 0.028 / 0.138 | 0.148 |
C2 is the one loss: it alone runs DA-V2, so with C2 held out DA-V2's walker behaviour is unseen (co-runs only).
The current model is fitted on co-runs only (it has no way to use walker traces). MCM fitted on co-runs only:
job MAE 0.052 / 0.033 / 0.061. Variants: linear (kappa fixed at 1e6) within 0.001-0.004 of the free fit (the
knee is not identified; the free fit runs to its 200 GB/s bound); reads-only pressure (v2, hwchar prior) job MAE
0.018 / 0.020 / 0.044, max 0.053 / 0.057 / 0.153 (best of the variants); per-cluster L2 term and free cross-kind
coupling: no gain, parameters not identified (DESIGN.md s8).

### 2c. Schedule level (predval_all.json): per node response p99 and missed-or-dropped %, 80 node-arm cases
| prediction | p99 relative error median / mean | missed-or-dropped error mean / max (pp) |
|---|---|---|
| the solver's own table (k3_mmkopt W-iso / W-int arms) | 0.093 / 0.96 | 6.8 / 60.7 |
| memctn re-timing of the same tables | 0.015 / 0.046 | 1.7 / 31.1 |
| own table (this campaign: W-int rerun, W-mc) | 0.056 / 0.91 | 2.5 / 21.5 |
| memctn re-timing (this campaign) | 0.032 / 0.078 | 1.0 / 21.5 |
The re-timing reproduces the per-node outcome of every W-int / W-iso table at the declared rates of C2 exactly
(clip 100, da2 100, vipl 60, loco 40 %). The miss errors are the student's tail: the mean model under-predicts
the student's p99 by 1.5-4 ms, and the W-int rerun's student misses (21.5 %, 11 %) are not predicted at all
(re-timed 0 %; only the tail-allowance re-timing flagged them: 32 % / 6 %). The largest p99 error is the new
arm's own student at 8 X100 cores time-sharing with ViPlanner: re-timed 8.6 ms, measured 16.4 ms. That
configuration has no training data (the student never ran on 8 X100 in a walker run), and it is where the
eviction state of DESIGN.md s8 would apply (ViPlanner groups on the same X100 cores between student jobs).

## 3. Solver cost
heft_edf with the model: 3-9 s per stack (8 laxity gates x 4 harm weights x price levels, each decode re-timed
over two hyperperiods), no fixed point, deterministic. Ablation (re-timing ranking without the decoder ledger):
re-timed at the tail allowance, the student misses 12 % (A declared) and 8 % (C2 reduced), and ViPlanner 40 %
(B declared), against 4 / 0 / 0 % with the ledger. The decoder-side cost model matters, not only the ranking.

## 4. Gaps found
- K3 PMU miss counters with overflow interrupts, or RISC-V Ssqosid / CBQRI, for MemGuard-style enforcement:
  unknown.
- Read / write, source-cluster and same-L2 terms are not identifiable from walker traces. They need controlled
  aggressor sweeps per victim kind (DESIGN.md s8).
- Footprint / eviction state (k3_hwchar e4x2) is not modelled. It is the likely cause of the student-on-8-X100
  under-prediction.
- The mean model leaves out the tail. The tail allowance is a per-model p95 factor, not a distribution.
- The CP-SAT encodings are designed only.
