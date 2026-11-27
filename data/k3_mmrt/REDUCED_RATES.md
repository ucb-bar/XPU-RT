# Reduced rates (pre-declared 2026-11-26 22:00 PST, before any walker / reference arm ran on the board)

Used only if the declared rates (k3_stacks specs) are infeasible for every arm. Open question Q181 to Dima (which
baseline counts) is not decided here; both rate sets are to be reported.

| stack | node | declared | reduced | deadline (reduced) | why |
|---|---|---|---|---|---|
| A, B, C2 | viplanner | 5 Hz, D 200 | 2 Hz | 500 ms (= period) | the coordinator's example (ViPlanner 2-3 Hz); 2 Hz keeps the 1000 ms hyperperiod; path-age budget becomes one period + one deadline = 1000 ms |
| C2 | da2_depth_2hz | 2 Hz, D 500 | 1 Hz | 1000 ms | depth is the largest perception load (240-1900 ms per job); halving it is the only C2 change |
| all | loco, clipseg, smolvla | unchanged | unchanged | unchanged | locomotion stays the 50 Hz / 20 ms hard node; it gets its own cores only if the solver chooses so |
