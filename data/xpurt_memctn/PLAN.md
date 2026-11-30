# xpurt_memctn: evaluation plan (pre-declared 2026-11-27, before any board run of this study)

Design: DESIGN.md. Code: XPU-RT branch `xpurt-memctn` (worktree /scratch2/dima/xpurt_memctn/XPU-RT, off
k3-mm-kernopt dc0215a), commit 8714e91. Study scripts: scripts/. Board dir /root/dima_k3_memctn.

## Frozen inputs
- Model parameters: work/mcm_params.json, sha256 1c73185f272de613766bb778e48f753ed9fcb372db1132396e19f1b296f6e8a0.
  Calibrated from existing measurements only: the 44 k3_mmkopt co-run traces (per group) and every k3_mmkopt walker
  board run (108 runs, 15 instances per (run, entry) cell), plus compulsory bytes per op group from the plans
  (scripts/group_bytes.py). Tail allowance = p95 of measured / predicted dispatch duration on those runs.
- No new microbenchmarks. The walker traces already hold multi-aggressor overlaps, widths 1-8 and same-L2 sharing
  (E#0+1 next to E#2+3, P#0+1 next to P#2+3), which the co-run set lacks; the triple / same-L2 microbenchmarks
  considered in DESIGN.md were therefore not needed to identify the parameters (rho_l2 is identified, see results).
- Schedules: work/sched/mc2_<SR>.json (heft_edf, core-time price auto, XPURT_MEMCTN on), re-timed
  (scripts memctn_retime.py --out, nominal) to work/sched/mc2rt_<SR>.json; tables board/up/tabs/w_mc_<SR>.txt
  (mm_tools table, epochs 32, warm 2), SR in Ad Bd C2d Ar Br C2r. Same binary (k3_mmkopt k3ir_mm), models.txt,
  groups and isolated profiles as k3_mmkopt.

## Arms (30 s runs, 3 runs each, interleaved by repetition: for r in 1..3, for SR in Ad Bd C2d Ar Br C2r, arms
in the order below)
- `W-mc shed FIFO`: walker, new tables, --shed 1 --fifo 20, through /root/dima_k3_watch/k3_rt_run.sh 150 k3_memctn.
- `W-int shed FIFO` (rerun of the current interference-aware fixed point, k3_mmkopt tables w_int_<SR>.txt
  unchanged), same launcher and flags.
- `c1` (hand partition rerun, k3_mmkopt round scripts r_<SR>_c1, stacks A and B only, as in k3_mmkopt), SCHED_OTHER
  with the original nice levels.
The k3_mmkopt board results of the same arms (2026-11-27) are reported next to the reruns, not pooled.

## Metrics (mm_tools analyze / anarun_ref.py, as k3_mmkopt)
Per node median over runs: missed-or-dropped %, response p99; path age p99; per-kind utilisation.

## Decision rule (per SR)
- Primary: the worst node's median missed-or-dropped %. `W-mc` WINS against an arm if its primary is lower by
  >= 1 percentage point, or both are below 1 % and the student (loco) median missed-or-dropped % is lower by
  >= 0.5 pp; LOSES under the mirrored condition; otherwise TIE.
- Reported for every SR, wins and losses alike; C2d (infeasible at declared rates in every k3_mmkopt arm) is
  reported with its per-node numbers.

## Model predictions declared before the runs (results/pred_mc2rt_*.json, results/pred_int_*.json)
Re-timed (nominal | at the tail allowance) missed-or-dropped %, per node:
| SR | W-mc nominal | W-mc tail | W-int nominal | W-int tail |
|---|---|---|---|---|
| Ad | all 0 | loco 4 | all 0 | loco 32 |
| Bd | all 0 | all 0 | all 0 | loco 6, vipl 20 |
| C2d | da2 100, vipl 40, loco 2 | da2 100, vipl 60, loco 2 | clip 100, da2 100, vipl 60, loco 40 | same |
| Ar | all 0 | all 0 | all 0 | loco 8 |
| Br | all 0 | all 0 | all 0 | loco 2 |
| C2r | all 0 | all 0 | all 0 | loco 4 |
Schedule-level prediction error is evaluated afterwards against the measured per-node numbers of both arms.

## Prediction-error evaluation (done before the board runs; results/)
- Co-run pairs, leave-one-trace-out, job level, both models refit without the held-out trace: results/loo_co.json.
- Board walker traces, leave one stack out (train on co-runs + walker runs of the other two stacks):
  results/lsso.json (convex phi) and results/lsso_linear.json (kappa fixed at 1e6).
- Schedule level: predicted vs measured per node for the k3_mmkopt W-iso / W-int tables (scripts/predict_all.py
  --board).
