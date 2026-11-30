# CP-SAT slack objective and guard band

This note describes two options of the CP-SAT solver (`xpu-rt/_cpsat_solve.py`): a slack objective that runs after
the makespan objective, and a guard band on every operation's core reservation. It then reports their effect on the
K3 navigation stacks, predicted by the memctn re-timing and measured on the board with the k3ir mm walker.

## Why makespan alone is not enough on periodic workloads

CP-SAT minimises the makespan of the aperiodic operations. When every network is periodic, as in the K3 stacks A, B
and C2, the makespan is fixed by the last release plus its chain: 985.43 ms on all six stacks. Every feasible
schedule then ties at the optimum, so the solver returns an arbitrary one. The cold CP-SAT schedules place 21 to 29
of the 50 loco instances within 1 ms of another network's group on the same cores. The k3ir walker runs each core's
list in order, so when that group overruns its profiled time, loco starts late. On the board, cold CP-SAT misses or
drops 28-30 % of loco instances on stack A at declared rates, against 6 % for heft_edf.

## Options

All three options are environment variables read by `cpsat_scheduler.build_payload`. With none of them set, the
solve is unchanged.

- `XPURT_CPSAT_OBJECTIVE`: `makespan` (default), `slack_min`, `slack_sum` or `slack_lex`. The slack modes solve in
  stages. Stage 1 minimises the makespan as before. Stage 2 holds the makespan at that value (or within
  `XPURT_CPSAT_MAKESPAN_TOL`, a fraction) and maximises the slack of each periodic instance, measured at its last
  operation as the time left before the instance's deadline. `slack_min` maximises the smallest slack, `slack_sum`
  the total, and `slack_lex` the smallest first and then the total with the smallest held. Stage 1 gets half of the
  time limit and the slack stages share the rest.
- `XPURT_CPSAT_SLACK_UNIT`: `norm` (default) divides each slack by its instance's window; `abs` keeps milliseconds.
- `XPURT_CPSAT_GUARD`: a factor σ ≥ 1. Each operation reserves σ times its duration on its cores, so the next
  operation on a core starts late only if this one overruns by more than (σ − 1) times its duration. Precedence and
  deadlines still use the real duration.

`LAST_SOLVE["stages"]` records each stage's status, makespan, smallest and total normalised slack, and smallest
absolute slack. Tests: `xpu-rt/tests/test_cpsat_slack_objective.py`.

## Results on the K3 stacks

The guard band combined with absolute slack (`slack_lex`, `abs`, σ = 1.2) keeps the optimal makespan. On the board it
gives the fewest loco misses for stack A at declared rates and stack C2 at reduced rates.
The table lists loco missed or dropped instances in percent for the two board repeats. ViPlanner, CLIPSeg and
DA-V2 missed no instance on these stacks.

| CP-SAT configuration | A declared | A reduced | C2 reduced |
|---|---|---|---|
| makespan (cold) | 29.7 / 27.9 | 5.6 / 6.2 | 23.3 / 24.5 |
| `slack_lex`, normalised | 11.4 / 12.3 | 2.0 / 1.7 | 11.0 / 10.0 |
| `slack_lex`, absolute | 12.4 / 11.9 | 1.6 / 1.7 | 7.8 / 8.3 |
| `slack_lex`, normalised, σ = 1.2 | 5.9 / 6.0 | 2.7 / 3.1 | 5.9 / 6.1 |
| `slack_lex`, absolute, σ = 1.2 | 4.1 / 4.1 | 1.7 / 1.3 | 2.2 / 3.0 |
| heft_edf (reference) | 6.1 / 5.9 | 1.4 / 1.6 | 7.7 / 6.8 |

Board runs use `scripts/k3_walker_feedback/run_k3mm_stacks.sh` with `K3MM_TABS` and `K3MM_TABLES` (32 hyperperiods,
two warm-up). The memctn re-timing predicted the same order: with σ = 1.2 and absolute slack, loco misses 0 % on
stacks A, B and C2 at both rates, also when every dispatch runs at its tail allowance. All numbers, predicted and
measured, are in `data/cpsat_slack/results.json`.

Each step removes one cause of loco misses:

1. **Slack breaks the tie.** At the same makespan, stage 2 moves loco instances away from the end of their windows,
   which halves the board misses on stacks A and C2.
2. **Absolute slack gives the short window its share.** A normalised max-min stops at about half of each window.
   For ViPlanner that is about 100 ms, more than it needs; for loco it is only 10 ms. Absolute slack lifts loco to
   its ceiling of 14.6 ms, the 20 ms window minus loco's own 5.4 ms. This lowers C2 reduced from 11 % to 8 %.
3. **The guard band protects the start of an instance.** When the group queued just ahead of loco on a core overruns,
   loco starts late, whatever its end-of-window slack. The 1.2 factor is the median ratio of walker time to profiled time on
   the K3 (`docs/memctn_aot.md`). With absolute slack it lowers A declared from 12 % to 4 % and C2 reduced from 8 %
   to 2-3 %. With normalised slack the gain is smaller, because loco then has less slack to absorb its own delay.

Stack C2 at declared rates is overloaded under every schedule: heft_edf drops every DA-V2 instance, and the slack
configurations keep DA-V2 and CLIPSeg at the cost of 47-63 % of loco. With σ = 1.2, CP-SAT returned no schedule for
it within 60 s.

## Cost

On the K3 stacks the makespan stays at its optimum, and on the 3-model workload (mlp_control, DroNet, YOLO) it stays
at 61.89 ms with σ = 1.2 as well. The slack stages are solved to optimality in 2-25 s on most stacks; on C2 at
declared rates they reach the full 120 s limit with a feasible solution. In the K3 solver comparison of
`plots/solver_pareto_k3_allcells.png`, which scores the planned makespan of 100 workload-arms, the guard band
lengthens the makespan on 48 of the cells that both it and cold CP-SAT solved. That comparison has no overruns, so
it shows the cost of the guard band and not its benefit. The slack objective without a guard matches cold CP-SAT on
75 of those cells and is longer on 4, where stage 1 used up its half of the time limit.
