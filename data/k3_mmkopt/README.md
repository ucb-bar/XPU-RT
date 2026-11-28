# k3_mmkopt: multi-model XPU-RT walker on the K3 with the k3-kernopt2 kernels

2026-11-27. Combines the two K3 lines of the day and reruns the k3_mmrt campaign (design:
DESIGN_k3_mmrt.md, a copy of /scratch2/dima/k3_mmrt/DESIGN.md) with the optimised kernels.

## Code
- ModelBlaster `k3-mm-kernopt` (worktree /scratch2/dima/k3_mmkopt/modelblaster): k3-mm-runtime 2c832aae + merge of
  k3-kernopt2 811ff176 (f9c6dbf0). Makefile: both new sources (k3mm.c, rowinv.c). The thread-local
  shared_scratch of kern_opt.c / kern_f16.c (k3-mm-runtime) is kept; k3-kernopt2's new scratch state is already
  `__thread`. k3mm.c gets the DDPM loop-invariant row hoist of the k3ir ddpm driver (rowinv.c, `--ddpm-hoist 1`
  default): planned per prepared kind after preparation, applied in the step glue on both kinds' op arrays.
- XPU-RT `k3-mm-kernopt` (worktree /scratch2/dima/k3_mmkopt/XPU-RT): k3-mm-runtime e1b248f + cherry-pick of the
  CP-SAT hint fix 1231c08 (1a288e0) + its regression test (42d7780).
- Board dir /root/dima_k3_mmkopt; k3ir_mm = k3ir_stacks = the merged build; k3ir_p1mm / k3ir_p2kopt = the two
  parents built from git (2c832aae, 811ff176).

## Changes to the k3_mmrt procedure
- Op groups recut on the new per-unit profile (same group counts: loco 1, vipl 8, clip 8, da2 12, svla 11). The
  old ViPlanner cut at unit 12 is unsafe with the new kernels (fused im2col + quantize), so the old groups cannot
  be reused.
- Interference fixed point damped (results/DAMPING.md, pre-declared): f_i = f_(i-1) + (g_i - f_(i-1)) / i, 2 % /
  8 rounds, final = last round.
- emu arm: node-level schedules re-solved for all six specs with node profiles = sum of the new group profiles
  (scripts/mk_nodegen.py); k3_mmrt used the k3_stacks node schedules (old profiles) at declared rates.
- c1: the same hand partition (k3_stacks load.json), new binary.
- Reduced rates unchanged (k3_mmrt/results/REDUCED_RATES.md).

## Results (board 2026-11-27, 138 runs, all rc 0; 54 FIFO runs through k3_rt_run.sh, no RT-guard kill)
- results/board_table.md (k3_mmrt format), results/board_table_paired.md (new / old kernels per arm).
- Numerics: work/v1_numerics.txt (walker and standalone outputs byte-identical to both parents on X4 and A4,
  alternating-kind walker byte-identical to the old walker); work/check_results.txt (`--check` 0 mismatches,
  every model, both kinds).
- No stack meets its declared rates in any arm. Closest: stack A declared, W-int FIFO: ViPlanner and CLIPSeg 0 %
  missed, student 1.8-1.9 % missed or dropped (old kernels: 34-100 %). B declared, W-int FIFO: student 4.4-4.8 %,
  others 0 %. C2 declared stays infeasible (CLIPSeg + DA-V2 100 % dropped with shedding).
- Reduced rates, 0 % missed or dropped on every node in all 3 runs: A with W-int shed FIFO, W-int noshed FIFO and
  W-iso shed FIFO; B with W-int shed FIFO (B W-int noshed FIFO and W-int noshed: 0 % median, one run 0.1 / 0.3 %
  student). C2 reduced: student 1.9-3.1 % missed (median), the other nodes 0 %.
- Damped fixed point: converged (<= 2 %) for Ar (4 rounds), Br (6), C2r (7); not within 8 rounds for Ad, Bd,
  C2d (last change 3.0-4.4 %, residual max(g/f)-1 = 0.19-0.30: the solver alternates between a cluster-per-node
  partition (every node 8 wide on one cluster, no hand-offs) and cross-cluster group placements (~20 hand-offs)).
- CP-SAT hint fix: inert on this path (auto + core-time price runs heft / heft_edf only; --solver cpsat is cold,
  no hint). results/cpsat_ab: cold CP-SAT on the isolated group specs, fix vs no fix identical (5 OPTIMAL in
  2-6 s, C2d UNKNOWN at 120 s with and without the fix).
