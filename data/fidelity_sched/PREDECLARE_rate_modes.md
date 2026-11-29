# Pre-declaration: per-mode detector rate in the XPU-RT mode table (two objectives)

Declared 2026-11-28 (PST) by the sweep agent before the study below was run (coordinator request, 2026-11-29 UTC).
Committed on the XPU-RT fidelity-sched branch as data/fidelity_sched/PREDECLARE_rate_modes.md.

## Allocation variables (per mode; modes = acquired / searching, keyed on the target-gate estimate: acquired iff the
estimate is valid and its variance < 0.01 m^2)
- detector width level (c8 / c12 / c16; c4 excluded: recall 0.17) and detector period 40 / 80 / 160 ms, or skip
  (no detection in that mode). Decode and PnP follow the detector period. MPC at its mandatory level (no closed-loop
  stake; values_sim*.json). Filter 20 ms, planner 80 ms as in operating_point.json. 100 MHz and 80 MHz, one tile.
- Feasibility and lane utilisation per mode: fidelity.schedule() (XPU-RT list scheduler on the hyperperiod) of the task
  set with that mode's (width, period).
- Expected success model: E[S] = S_full - sum_m L_m(option_m), with L_m the mode-local success loss measured in the
  closed loop (results/values_rate/rate_surface.json, 400 paired episodes; additive across modes = assumption, checked
  by one closed-loop run of the chosen table).
- "Static" = the same option in both modes.

## Objective (a): minimum expected lane utilisation sum_m p_m util_m subject to E[S] >= the E[S] of the best feasible
static option (max E[S]; ties -> lower utilisation). Reported: utilisation of best static vs mode table, and the whole
utilisation-vs-E[S] frontier for both.

## Objective (b): maximise E[S] + w_bg * v_bg(f), f = 1 - sum_m p_m util_m (lane time left for a background task).
Background task (declared, not tuned): a periodic mapping / VLM-style job on the same hart, preemptible, lowest priority,
value v_bg(f) = sqrt(min(f, 0.40) / 0.40) (concave, saturates when it gets 40 % of the lane), weight w_bg = 0.10
(full background value = 10 success points). Reported: best static vs mode table, E[S], f, total, at 80 and 100 MHz.

## Reported either way
Both objectives at 80 and 100 MHz, chosen options per mode, and the closed-loop check of the objective-(a) table.
If the mode table shows a gain, one point is validated on Zephyr/FireSim with the fid_sched flow if U250 time allows;
otherwise host simulator only, labelled.
