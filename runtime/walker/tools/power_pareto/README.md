# power-pareto (VENTUNO Q, 2026-12-03, PRELIMINARY)

Per-node energy-profiling harness, profiled power model, same-fidelity placement Pareto of the case-study mode tables,
peak-power analysis. Paths point at the study directory /scratch2/dima/power_pareto (results/, figs/, eph/, stage/).

- Harness: `ep_tables.py FAMILY` (tables, models file, mode sequence) -> `mk_ep.sh TAG FAMILY` (write the arbiter job) ->
  `sub.sh TAG` (submit, separately) -> `ep_analyze.py TAG FAMILY` -> `ep_profile.py --tags ...` (results/energy_profile.json,
  the PROFILE `_energy` block for xw_vq_devices.py / power_budget.py).
- Validation: `ep_validate.py` (23 fitted-model configs, scenario phases), `pp_board.py` (board Pareto points).
- Pareto: `pp_solve.py` / `solve_pp.sh` (placement variants, CP-SAT, `XPURT_POWER_CONSTRAINTS`), `pp_pareto.py fixed|eps|joint`,
  `pp_cmd.py` (voice-command forms x parser spreading), `pp_joint.py`, `pp_set.py` + `mk_run.sh` (board sets),
  `analyze_pp.py`, `pp_figs.py`; `peak_power.py` (35 ms INA232 peaks per table); `sensors.sh` (power-sensor listing).
