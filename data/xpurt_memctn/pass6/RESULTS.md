# xpurt_memctn re-solved on the pass-6 kernels (k3ir_r6), 2026-11-28

K3 kernel pass 6, item 6. Arms, metrics and decision rule are those of /scratch2/dima/xpurt_memctn/PLAN.md. The
binary is k3ir_r6 (ModelBlaster k3-kernopt6 990dc87c, sha256 566418fb...), used as both k3ir_mm and k3ir_stacks in
/root/dima_k3_memctn6. Workspace: /scratch2/dima/k3_kernopt6/memctn (scripts/, work/, res/, up/).

## What was done
1. **Isolated group profiles.** Re-profiled with k3ir_r6 using the same procedure as k3_mmkopt: round s2, every
   model x kind x width 1/2/4/8, the same groups.json, models.txt and profile tables, SCHED_OTHER, one locked hold
   of 86 s. The new profile is work/profile_iso.json (sha256 e6c7a574...). Whole-job time, new / old:
   - ViPlanner: A100 0.49-0.51, X100 0.66-0.72.
   - CLIPSeg: A100 0.54-0.66, X100 0.73-0.80.
   - SmolVLA: A100 0.64-0.67, X100 0.88-0.91.
   - DA-V2: A100 0.87-0.88, X100 0.75-0.77.
   - Student: A100 0.86-0.91, X100 0.94 at widths 1-2 and 1.04 at widths 4-8.
2. **Re-solve.**
   - W-mc: heft_edf with XPURT_MEMCTN on (xpurt-memctn worktree, HEAD dbb7ba5), re-timed nominal with
     memctn_retime.py --out, then mm_tools table --epochs 32 --warm 2. Check: the same command on the old profiles
     reproduces the study's mc2_Ad.json exactly (106 of 106 dispatches with the same placement and start time).
   - W-int: iso solve, then the damped fixed point (k3_mmkopt fixpoint.sh procedure and its XPU-RT worktree,
     solver auto).
     - Converged (<= 2 %): Ad (5 rounds, residual 0.035), C2d (5, 0.049), Ar (2, 0.011), C2r (6, 0.047).
     - Not converged within 8 rounds: Bd and Br (last change 4.5 %, residual 0.153).
   - **Model parameters kept**: work/mcm_params.json (sha256 1c73185f...) and the W-int interference model
     k3_mmkopt/work/interf_model.json (0f864675...) are both unchanged, because no per-group co-run traces were taken
     with the new kernels. The pass-6 co-run jobs on the board (cf_*) are whole-node stack co-runs, not fit.py's
     victim/aggressor group traces. Refitting on this campaign's own walker runs and then scoring the same runs
     would be circular.
   - New tables: up/tabs/w_mc_<SR>.txt and up/tabs/w_int_<SR>.txt for SR in Ad Bd C2d Ar Br C2r.
3. **Board.**
   - 66 runs of 30 s, interleaved by repetition: for r in 1..3, for SR, the arms in the order W-mc (new),
     W-int (new), c1 (Ad, Bd, Ar, Br), W-mc with the OLD tables (the study's w_mc_<SR>, the same files pass 5 ran
     as w_*_fmc1).
   - Walker arms: /root/dima_k3_watch/k3_rt_run.sh 150 k3_memctn6 -- ./k3ir_mm mm ... --shed 1 --fifo 20.
     c1 used k3_mmkopt's r_<SR>_c1 scripts (SCHED_OTHER, original nice levels).
   - All 66 runs rc 0, every idle check before and after OK (134), longest hold 50 s.
4. **Analysis**: mm_tools analyze (walker) and anarun_ref.py (c1), as in the study; scripts/agg.py.

## 1. Per arm: node, median missed-or-dropped % (per run), median response p99 ms
mc = W-mc new tables, int = W-int new tables, c1 = hand partition, mcold = W-mc old tables on k3ir_r6.

| SR | arm | runs | node: median missed-or-dropped % (per run), median response p99 ms |
|---|---|---|---|
| Ad | mc | 3 | clip 0.0 (0.0, 0.0, 0.0), p99 146.9; loco 0.0 (0.0, 0.0, 0.0), p99 10.6; vipl 0.0 (0.0, 0.0, 0.0), p99 73.8 |
| Ad | int | 3 | clip 0.0 (0.0, 0.0, 0.0), p99 117.5; loco 0.1 (0.0, 0.1, 0.1), p99 19.4; vipl 0.0 (0.0, 0.0, 0.0), p99 165.8 |
| Ad | c1 | 3 | clip 0.0 (0.0, 0.0, 0.0), p99 307.1; loco 2.7 (2.9, 2.7, 1.8), p99 26.1; vipl 0.0 (0.0, 0.0, 0.0), p99 69.5 |
| Ad | mcold | 3 | clip 0.0 (0.0, 0.0, 0.0), p99 316.3; loco 0.0 (0.0, 0.0, 0.0), p99 10.5; vipl 0.0 (0.0, 0.0, 0.0), p99 84.6 |
| Bd | mc | 3 | loco 0.0 (0.0, 0.0, 0.0), p99 8.4; svla 0.0 (0.0, 0.0, 0.0), p99 317.6; vipl 0.0 (0.0, 0.0, 0.0), p99 84.8 |
| Bd | int | 3 | loco 0.1 (0.1, 0.1, 0.2), p99 19.5; svla 0.0 (0.0, 0.0, 0.0), p99 313.0; vipl 0.0 (0.0, 0.0, 0.0), p99 153.1 |
| Bd | c1 | 3 | loco 0.3 (0.3, 0.4, 0.0), p99 17.8; svla 0.0 (0.0, 0.0, 0.0), p99 680.0; vipl 0.0 (0.0, 0.0, 0.0), p99 66.3 |
| Bd | mcold | 3 | loco 0.0 (0.0, 0.0, 0.0), p99 9.5; svla 0.0 (0.0, 0.0, 0.0), p99 271.8; vipl 0.0 (0.0, 0.0, 0.0), p99 139.7 |
| C2d | mc | 3 | clip 0.0 (0.0, 0.0, 0.0), p99 317.9; da2 0.0 (0.0, 0.0, 0.0), p99 447.7; loco 2.0 (2.0, 2.0, 2.0), p99 17.1; vipl 0.0 (0.0, 0.0, 0.0), p99 76.4 |
| C2d | int | 3 | clip 0.0 (0.0, 0.0, 0.0), p99 200.2; da2 0.0 (0.0, 0.0, 0.0), p99 361.2; loco 5.0 (4.3, 5.0, 5.3), p99 22.0; vipl 0.0 (0.0, 0.0, 0.0), p99 133.9 |
| C2d | mcold | 3 | clip 0.0 (0.0, 0.0, 0.0), p99 278.3; da2 50.0 (50.0, 50.0, 50.0), p99 425.2; loco 2.1 (2.1, 2.1, 2.1), p99 19.3; vipl 40.0 (40.0, 40.0, 40.0), p99 139.2 |
| Ar | mc | 3 | clip 0.0 (0.0, 0.0, 0.0), p99 92.0; loco 0.0 (0.0, 0.0, 0.0), p99 7.5; vipl 0.0 (0.0, 0.0, 0.0), p99 175.2 |
| Ar | int | 3 | clip 0.0 (0.0, 0.0, 0.0), p99 93.5; loco 0.0 (0.0, 0.0, 0.0), p99 15.1; vipl 0.0 (0.0, 0.0, 0.0), p99 205.6 |
| Ar | c1 | 3 | clip 0.0 (0.0, 0.0, 0.0), p99 310.3; loco 0.7 (0.7, 0.7, 0.9), p99 19.2; vipl 0.0 (0.0, 0.0, 0.0), p99 68.4 |
| Ar | mcold | 3 | clip 0.0 (0.0, 0.0, 0.0), p99 94.8; loco 0.0 (0.0, 0.0, 0.0), p99 15.0; vipl 0.0 (0.0, 0.0, 0.0), p99 289.0 |
| Br | mc | 3 | loco 0.0 (0.0, 0.0, 0.0), p99 8.5; svla 0.0 (0.0, 0.0, 0.0), p99 245.7; vipl 0.0 (0.0, 0.0, 0.0), p99 85.2 |
| Br | int | 3 | loco 0.1 (0.1, 0.1, 0.1), p99 19.4; svla 0.0 (0.0, 0.0, 0.0), p99 293.5; vipl 0.0 (0.0, 0.0, 0.0), p99 153.5 |
| Br | c1 | 3 | loco 0.1 (0.2, 0.1, 0.0), p99 17.2; svla 0.0 (0.0, 0.0, 0.0), p99 634.4; vipl 0.0 (0.0, 0.0, 0.0), p99 65.8 |
| Br | mcold | 3 | loco 0.0 (0.0, 0.0, 0.0), p99 9.5; svla 0.0 (0.0, 0.0, 0.0), p99 217.6; vipl 0.0 (0.0, 0.0, 0.0), p99 139.8 |
| C2r | mc | 3 | clip 0.0 (0.0, 0.0, 0.0), p99 92.2; da2 0.0 (0.0, 0.0, 0.0), p99 416.1; loco 0.0 (0.0, 0.0, 0.0), p99 7.5; vipl 0.0 (0.0, 0.0, 0.0), p99 177.1 |
| C2r | int | 3 | clip 0.0 (0.0, 0.0, 0.0), p99 133.5; da2 0.0 (0.0, 0.0, 0.0), p99 307.4; loco 0.0 (0.0, 0.0, 0.0), p99 17.4; vipl 0.0 (0.0, 0.0, 0.0), p99 254.5 |
| C2r | mcold | 3 | clip 0.0 (0.0, 0.0, 0.0), p99 79.6; da2 0.0 (0.0, 0.0, 0.0), p99 812.3; loco 0.0 (0.0, 0.0, 0.0), p99 10.4; vipl 0.0 (0.0, 0.0, 0.0), p99 224.8 |

- Dropped vs late:
  - C2d W-mc: the student's 2.0 % is 30 shed jobs out of 1500 in every run (one per hyperperiod) and 0 late.
  - C2d W-int: student 34-48 late + 30-31 dropped per run.
  - C2d W-mc old tables: DA-V2 30 of 60 dropped, ViPlanner 60 of 150 dropped.
- Path age p99 (ms), new W-mc / new W-int / c1 / old-table W-mc:

  | SR | new W-mc | new W-int | c1 | old-table W-mc |
  |---|---|---|---|---|
  | Ad | 254 | 360 | 260 | 274 |
  | Bd | 274 | 340 | 260 | 314 |
  | C2d | 260 | 320 | - | 700 |
  | Ar | 568 | 606 | 560 | 612 |
  | Br | 574 | 640 | 560 | 614 |
  | C2r | 568 | 638 | - | 573 |

## 2. Decision rule (PLAN.md), per SR
Primary: the worst node's median missed-or-dropped %. WIN or LOSE needs a gap of at least 1 pp. When both arms are
below 1 %, the student's median decides instead, with a gap of at least 0.5 pp.

| SR | W-mc worst node | W-int worst node | c1 worst node | W-mc old tables worst node | W-mc vs W-int | W-mc vs c1 | W-mc new vs W-mc old tables |
|---|---|---|---|---|---|---|---|
| Ad | loco 0.0 | loco 0.1 | loco 2.7 | loco 0.0 | TIE | WIN | TIE |
| Bd | loco 0.0 | loco 0.1 | loco 0.3 | loco 0.0 | TIE | TIE | TIE |
| C2d | loco 2.0 | loco 5.0 | - | da2 50.0 | WIN | - | WIN |
| Ar | loco 0.0 | loco 0.0 | loco 0.7 | loco 0.0 | TIE | WIN | TIE |
| Br | loco 0.0 | loco 0.1 | loco 0.1 | loco 0.0 | TIE | TIE | TIE |
| C2r | loco 0.0 | loco 0.0 | - | loco 0.0 | TIE | - | TIE |

Reading:
- **Stack C2 at declared rates is feasible for the first time.** W-mc runs every node at 0 % missed except the
  student, which is at 2.0 % from one planned shed per hyperperiod (0 late). CLIPSeg, DA-V2 and ViPlanner are at
  0 %. In the study every arm dropped DA-V2 in 100 % of its jobs: W-mc gave loco 5.7, vipl 40, da2 100. Here W-mc
  beats W-int (student 5.0 %) by 3 pp.
- **Stacks A and B, and every reduced rate**: all arms except c1 are at or below 0.1 % on every node.
  - W-mc vs W-int is a TIE on all five SRs (W-int's student: 0.1 % at Ad, Bd and Br, 0 at Ar and C2r).
  - W-mc vs c1: WIN at Ad (c1 student 2.7 %) and Ar (0.7 %); TIE at Bd (0.3 %) and Br (0.1 %).
  - Compared with the study run (W-int: Ad 21.5 %, Bd 11.0 %), the kernels removed the W-int deficit. What is left
    between the two arms is slack: student p99 is 7.5-10.6 ms under W-mc against 15.1-19.5 ms under W-int.
    Other nodes' p99 under W-mc vs W-int:
    - ViPlanner p99 is about half: Ad 74 vs 166, Bd 85 vs 153, Br 85 vs 154, C2d 76 vs 134 ms.
    - CLIPSeg p99 is higher under W-mc (Ad 147 vs 118, C2d 318 vs 200 ms), inside its 500 ms deadline.
- **Re-solving vs kernels** (new vs old tables, both on k3ir_r6):
  - Re-solving matters where the old schedules had no feasible placement: C2d goes from da2 50 % and vipl 40 % to
    0 %.
  - At the other SRs it moves no verdict: both are 0 % on every node.
  - It shortens the old schedules' long paths: ViPlanner p99 at Ad 85 -> 74, Bd 140 -> 85, Ar 289 -> 175 and
    Br 140 -> 85 ms; DA-V2 p99 at C2r 812 -> 416 ms; student p99 at Ar 15.0 -> 7.5 ms.
  - Costs: CLIPSeg p99 is higher at C2r (80 -> 92 ms) and C2d (278 -> 318 ms), and SmolVLA p99 is higher at Bd
    (272 -> 318 ms) and Br (218 -> 246 ms), all inside their deadlines.
  - The old-table runs reproduce pass 5's k3ir_r2 numbers (Ad student p99 10.1 -> 10.5 ms, Bd 8.9 -> 9.5 ms).

## 3. Model predictions (re-timing, mcm_params.json, new profiles) vs measured
Format: predicted miss-or-drop at nominal / at the tail allowance (p99 nominal / tail) -> measured median
(median p99). The "W-mc old tables" column re-times the study's mc2rt schedules on the new profiles.

| SR | node | W-mc new: pred nom / tail -> measured | W-int new: pred nom / tail -> measured | W-mc old tables (new profiles): pred nom / tail -> measured |
|---|---|---|---|---|
| Ad | clip | 0.0 / 0.0 % (p99 148.9 / 162.9) -> 0.0 % / p99 146.9 | 0.0 / 0.0 % (p99 128.6 / 144.7) -> 0.0 % / p99 117.5 | 0.0 / 0.0 % (p99 315.7 / 324.1) -> 0.0 % / p99 316.3 |
| Ad | loco | 0.0 / 0.0 % (p99 11.5 / 13.0) -> 0.0 % / p99 10.6 | 12.0 / 50.0 % (p99 22.5 / 25.1) -> 0.1 % / p99 19.4 | 0.0 / 0.0 % (p99 11.3 / 12.9) -> 0.0 % / p99 10.5 |
| Ad | vipl | 0.0 / 0.0 % (p99 74.7 / 86.6) -> 0.0 % / p99 73.8 | 0.0 / 0.0 % (p99 174.0 / 190.7) -> 0.0 % / p99 165.8 | 0.0 / 0.0 % (p99 83.5 / 90.3) -> 0.0 % / p99 84.6 |
| Bd | loco | 0.0 / 0.0 % (p99 9.6 / 12.5) -> 0.0 % / p99 8.4 | 8.0 / 42.0 % (p99 20.7 / 23.2) -> 0.1 % / p99 19.5 | 0.0 / 0.0 % (p99 10.5 / 11.8) -> 0.0 % / p99 9.5 |
| Bd | svla | 0.0 / 0.0 % (p99 316.7 / 346.2) -> 0.0 % / p99 317.6 | 0.0 / 0.0 % (p99 331.7 / 355.5) -> 0.0 % / p99 313.0 | 0.0 / 0.0 % (p99 269.0 / 273.5) -> 0.0 % / p99 271.8 |
| Bd | vipl | 0.0 / 0.0 % (p99 85.2 / 109.9) -> 0.0 % / p99 84.8 | 0.0 / 0.0 % (p99 157.6 / 176.5) -> 0.0 % / p99 153.1 | 0.0 / 0.0 % (p99 139.9 / 145.7) -> 0.0 % / p99 139.7 |
| C2d | clip | 0.0 / 0.0 % (p99 318.2 / 349.6) -> 0.0 % / p99 317.9 | 0.0 / 0.0 % (p99 213.4 / 236.4) -> 0.0 % / p99 200.2 | 0.0 / 0.0 % (p99 278.8 / 285.0) -> 0.0 % / p99 278.3 |
| C2d | da2 | 0.0 / 0.0 % (p99 453.8 / 462.1) -> 0.0 % / p99 447.7 | 0.0 / 0.0 % (p99 394.2 / 450.4) -> 0.0 % / p99 361.2 | 50.0 / 50.0 % (p99 426.3 / 470.2) -> 50.0 % / p99 425.2 |
| C2d | loco | 6.0 / 12.0 % (p99 23.5 / 18.9) -> 2.0 % / p99 17.1 | 34.0 / 70.0 % (p99 23.1 / 26.7) -> 5.0 % / p99 22.0 | 6.0 / 22.0 % (p99 21.2 / 24.2) -> 2.1 % / p99 19.3 |
| C2d | vipl | 0.0 / 0.0 % (p99 74.5 / 98.4) -> 0.0 % / p99 76.4 | 0.0 / 0.0 % (p99 150.4 / 178.8) -> 0.0 % / p99 133.9 | 40.0 / 40.0 % (p99 141.2 / 152.7) -> 40.0 % / p99 139.2 |
| Ar | clip | 0.0 / 0.0 % (p99 93.8 / 98.7) -> 0.0 % / p99 92.0 | 0.0 / 0.0 % (p99 95.6 / 99.9) -> 0.0 % / p99 93.5 | 0.0 / 0.0 % (p99 96.7 / 101.0) -> 0.0 % / p99 94.8 |
| Ar | loco | 0.0 / 0.0 % (p99 10.4 / 12.3) -> 0.0 % / p99 7.5 | 8.0 / 16.0 % (p99 20.4 / 25.1) -> 0.0 % / p99 15.1 | 8.0 / 12.0 % (p99 20.4 / 25.1) -> 0.0 % / p99 15.0 |
| Ar | vipl | 0.0 / 0.0 % (p99 175.1 / 189.4) -> 0.0 % / p99 175.2 | 0.0 / 0.0 % (p99 208.1 / 231.4) -> 0.0 % / p99 205.6 | 0.0 / 0.0 % (p99 287.2 / 299.3) -> 0.0 % / p99 289.0 |
| Br | loco | 0.0 / 0.0 % (p99 9.6 / 12.3) -> 0.0 % / p99 8.5 | 4.0 / 26.0 % (p99 20.2 / 24.6) -> 0.1 % / p99 19.4 | 0.0 / 0.0 % (p99 10.5 / 11.8) -> 0.0 % / p99 9.5 |
| Br | svla | 0.0 / 0.0 % (p99 241.7 / 263.2) -> 0.0 % / p99 245.7 | 0.0 / 0.0 % (p99 307.6 / 324.6) -> 0.0 % / p99 293.5 | 0.0 / 0.0 % (p99 213.1 / 220.4) -> 0.0 % / p99 217.6 |
| Br | vipl | 0.0 / 0.0 % (p99 85.2 / 98.6) -> 0.0 % / p99 85.2 | 0.0 / 0.0 % (p99 157.6 / 177.7) -> 0.0 % / p99 153.5 | 0.0 / 0.0 % (p99 139.9 / 145.7) -> 0.0 % / p99 139.8 |
| C2r | clip | 0.0 / 0.0 % (p99 93.8 / 98.7) -> 0.0 % / p99 92.2 | 0.0 / 0.0 % (p99 137.6 / 141.4) -> 0.0 % / p99 133.5 | 0.0 / 0.0 % (p99 81.1 / 86.0) -> 0.0 % / p99 79.6 |
| C2r | da2 | 0.0 / 0.0 % (p99 415.9 / 418.2) -> 0.0 % / p99 416.1 | 0.0 / 0.0 % (p99 325.6 / 363.1) -> 0.0 % / p99 307.4 | 0.0 / 0.0 % (p99 809.1 / 818.3) -> 0.0 % / p99 812.3 |
| C2r | loco | 0.0 / 0.0 % (p99 10.4 / 12.9) -> 0.0 % / p99 7.5 | 12.0 / 40.0 % (p99 21.0 / 22.7) -> 0.0 % / p99 17.4 | 0.0 / 0.0 % (p99 11.3 / 12.9) -> 0.0 % / p99 10.4 |
| C2r | vipl | 0.0 / 0.0 % (p99 177.7 / 193.8) -> 0.0 % / p99 177.1 | 0.0 / 0.0 % (p99 262.6 / 286.8) -> 0.0 % / p99 254.5 | 0.0 / 0.0 % (p99 223.5 / 230.3) -> 0.0 % / p99 224.8 |

Prediction error over 20 node-SR cases per arm:

| arm | p99 relative error, median of the absolute value | p99 relative error, mean signed | miss-or-drop error at nominal, mean of the absolute value / largest | miss-or-drop error at the tail allowance, mean of the absolute value / largest |
|---|---|---|---|---|
| W-mc new | 0.015 | +0.077 | 0.2 / +4 pp | 0.5 / +10 pp |
| W-int new | 0.055 | +0.081 | 3.6 / +29 pp | 11.9 / +65 pp |
| W-mc old tables | 0.014 | +0.041 | 0.6 / +8 pp | 1.6 / +20 pp |

- The sign has flipped since the study. The model now **over**-predicts the student's tail, where on the old kernels
  it under-predicted it by 1.5-4 ms.
  - Student p99, predicted minus measured: W-mc +0.9 to +6.4 ms; W-int +0.8 to +5.3 ms.
  - The W-int student, planned at about 19 ms on X100 0-1, is predicted at 8-12 % missed (nominal) and 42-50 %
    (tail) on Ad and Bd. It measures 0.1 %.
- The non-student nodes are predicted closely: W-mc ViPlanner, CLIPSeg, SmolVLA and DA-V2 are within about 2 % of
  measured p99, and every planned drop (C2d) is reproduced exactly.
- The parameters were fitted on k3-kernopt2 kernels. The pressure term (bytes per group / isolated time) assumes
  the same bytes reach DRAM, so faster kernels press harder in the model. The over-prediction suggests that the
  pass-3..6 kernels do not move proportionally more traffic past L2; for example, grouped operand loads and
  weights read once per n-group cut DRAM bytes. The parameters need new per-group co-run traces to be refitted.

## 4. What changed in the schedules
CPU sets per node, as dispatch counts; old -> new.
- **W-mc, A / B / C2 declared**:
  - The student stays on all 8 X100 (X0-7) and, on C2d, moves there from X100 0-1.
  - ViPlanner leaves the X100 cluster entirely: Ad A8-15 x30 + X0-7 x10 -> A8-15 x35 + A8-9 x5; Bd X0-7 x25 ->
    A8-15 / A8-11 only; C2d X4-7 / X2-3 + A100 -> A8-15 x35 + A8-9 x5.
  - The X100 cluster therefore no longer time-shares between student jobs and ViPlanner groups (the configuration
    whose eviction state the study flagged).
  - CLIPSeg stays at width 8 on the A100s.
  - On C2d, DA-V2 splits between A8-15 and X0-7 (11 each, + 2 A12-15), where it used to be spread over X100 2-3,
    4-7 and A100. Planned job spans (ms):

    | node | old | new |
    |---|---|---|
    | DA-V2 | 538 | 415 |
    | ViPlanner | 179 | 66 |
    | CLIPSeg | 302 | 237 |
    | student | 15.5 | 8.6 |

- **W-mc, reduced rates**:
  - Ar: the student moves from X0-1 (14.2 ms span) to X0-7 (6.7 ms), and ViPlanner from X4-7 to mostly the A100s.
  - C2r: DA-V2 moves from A8-15 x12 (584 ms span) to X0-7 x7 + A100 (250 ms).
  - Br: ViPlanner goes A100-only.
- **W-int**: the fixed point still puts the student on X100 0-1 (Ad, Bd, Br, C2d, C2r; Ar moves to X0-1 from
  X0-7), with planned spans of 17.3-19.2 ms against its 20 ms deadline. ViPlanner moves from X4-7 + A100 to
  narrow A100 gangs (A8-9, A8-11, A12-15), and CLIPSeg's span halves (Ad 258 -> 119 ms).

## 5. Files
- Report: this file. Aggregates: memctn/work/agg.md, memctn/work/agg.json; predictions: memctn/work/pred6.json.
- Profiles: memctn/work/profile_iso.json and memctn/work/s2/*.csv.
- Schedules: memctn/work/sched/{mc2,mc2rt,iso,int}_<SR>.json.
- Fixed-point rounds: memctn/work/fix/<SR>/.
- Tables: memctn/up/tabs/.
- Per-run results: memctn/res/*.json; traces: memctn/board/, memctn/board_runs/.
- Scripts in memctn/scripts/: solve_mc.sh, solve_int.sh, fixpoint.sh, resolve_all.sh, mkrounds.py, mrun.sh,
  campaign.sh, predict6.py, schedsum.py, agg.py.
