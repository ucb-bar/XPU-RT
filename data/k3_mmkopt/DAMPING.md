# Damped interference fixed point (pre-declared 2026-11-27, before any k3_mmkopt fixed-point round ran)

k3_mmrt (DESIGN.md s4/s6) used f_i = max(f_(i-1), g_i) (monotone), stop at max relative change <= 2 % or 4
rounds, keep the round with the fewest solver window misses. It converged in 1 of 6 specs.

k3_mmkopt rule (same model use otherwise):

- g_i = overlap-weighted factors per (node, group, kind, width), max over the instances of schedule i-1
  (schedule 0 = isolated profiles), unchanged code (interf.py factors).
- f_0 = 1. f_i = f_(i-1) + (g_i - f_(i-1)) / i, i >= 1: f_i is the running mean of g_1..g_i (Mann iteration with
  step 1/i, monotone decreasing). An entry absent from schedule i-1 keeps f_(i-1).
- Stop when the max relative change |f_i / f_(i-1) - 1| <= 2 % or after 8 rounds.
- Final schedule = the last round's solve (no selection by solver misses).
- Reported per spec: rounds, converged yes/no, solver window misses per round, and the self-consistency residual
  max(g_(final+1) / f_final) - 1 measured on the final schedule (how far the final factors under-price the
  co-runners the solver chose; the 1/i step forces small changes, so the residual is the honest check).
