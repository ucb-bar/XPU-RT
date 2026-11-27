# k3_mmrt: multi-model XPU-RT walker on the K3, navigation stacks at op-group granularity

Study dir /scratch2/dima/k3_mmrt (design: DESIGN.md here). Runtime: ModelBlaster branch k3-mm-runtime,
harness_k3ir/src/k3mm.c (`k3ir mm`) and harness_k3ir/mm_tools.py.

- groups.json: op-group cuts per model (unit ranges of the job program; cost-balanced on the board's per-unit
  times at 8 X100 / 8 A100, safe cuts only). profile_iso.json: per-group median ms, isolated, warm, walker on the
  board 2026-11-27 (kind X/A, width 1/2/4/8). gen_iso/: the same as an XPU-RT profile tree (XPURT_GEN_ROOT).
- specs/g_<S>d.json: stacks A, B, C2 at the declared rates (k3_stacks specs), group-level; g_<S>r.json: the
  pre-declared reduced rates (REDUCED_RATES.md).
- schedules/iso_*.json: solved with isolated profiles (scripts/solve.sh: --solver auto --core-time-price auto,
  contract_k3ir_mm.json adds op k3ir_group); node_*r.json: node-level schedules of the reduced specs (reference
  emulation arm).
- scripts/: the study's drivers (tables, interference fit and fixed point, rounds, analysis, campaign).
