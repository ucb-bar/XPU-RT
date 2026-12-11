# Rule-based structure solver (`--solver heur | heur+cpsat`, opt-in)

**Status: preliminary, evaluation in progress.** The rules were mined from, and tuned on, K1 workloads (4 + 4 harts).
On other device models the rules may find no structure; `heur+cpsat` then runs the regular CP-SAT path.

`xpu-rt/heur_solver.py` is a deterministic version of the agent solver (`xpu-rt/agent_solver.py`), with no LLM at
solve time. It proposes the same kind of structure the agent proposes: a team per network, instance or op-group range,
rotations, short single-hart choice lists and windows. The rules behind the proposals were mined from the agent's K1
transcripts. Each structure is timed by the agent solver's structure-fixed CP-SAT subsolve (`_cpsat_subsolve.py`) and
checked by its checker (`agent_solver.check`). The checks cover overlap, windows, group order, frame edges, the per-hart
cap and planned misses. With `XPURT_PAIR_FACTORS` set, they also cover the measured pairwise co-run replay.

- `heur` returns the best structure's table.
- `heur+cpsat` hands that table to the regular CP-SAT path as a hint, as `agent+cpsat` does. At a ladder step where no
  structure passes, it runs the regular CP-SAT path unchanged.

Defaults are unchanged: nothing runs unless `--solver heur` or `--solver heur+cpsat` is given.

## How it works

1. **Roles from the data, never from network names.**
   - Clusters are the widest teams that are not the all-hart team (K1: 0123 | 4567; K3 device model: X100 0-7 |
     A100 8-15).
   - A network is `filler` when it has >= 4 instances and its cheapest single-hart time is <= 1/4 of its window.
   - A network is `fast` when it has >= 4 instances and some team narrower than a whole cluster fits its window.
   - Every other network is `long`: few instances, a network that needs a whole cluster, or one chained to another
     non-filler network by a same-frame (lag 0) edge.
2. **Sound bounds.** Two checks skip a ladder step without solving: the frame-edge chain against the window, and the
   window-aware hart time against `n_harts x cap x H`.
3. **Structure enumeration.** A depth-first search covers fast home teams x migration options x one team per long
   instance on a block timeline. The timeline is an exact list schedule of the long blocks, frame edges and fast
   migrations. The search prunes on the per-hart cap and on window ends, inflated by the measured co-run factors when a
   table is set. Fillers get up to 3 single harts each.
4. **Ranking.** Structures are ordered by:
   1. fewest migrations;
   2. one team per network;
   3. co-run exposure;
   4. planned peak load;
   5. hart time;
   6. a stable name order.
5. **Subsolve.** The top K structures are timed in fixed-order batches. Each structure runs under every setting of the
   subsolve portfolio, and every setting is deterministic. The lowest-ranked passing structure wins.
6. **Repair.** When no structure passes, the structures whose only fault is co-run lateness are re-timed. Each late
   job's window is tightened by its replay overrun, for up to 2 rounds.
7. **Large specs.** Above `XPURT_HEUR_LIST_OPS` (20000) ops, structures are timed by `list_time`, a deterministic ASAP
   timing of the fixed structure, instead of the CP-SAT subsolve. On the FireSim bimodal cells (74,747 ops) the
   subsolve reaches no table, while `list_time` takes 0.3-2 s.
8. **Bounded memory.** Fast-home combinations are enumerated by backtracking, capped at `XPURT_HEUR_COMBOS` (2000).
   The full product of 8 fast networks' options exhausted 16 GB on hw-suite K3 P3.

The same spec with the same settings gives the same table on any host, at any `XPURT_HEUR_BATCH`.

## Invocation

```bash
export XPURT_CPSAT_PYTHON=/path/to/python-with-ortools      # interpreter for _cpsat_subsolve.py (required)
export XPURT_CPSAT_UTILCAP="0.91,<H ms>"                    # per-hart cap, as for --solver cpsat
python scripts/run_xpurt_schedule.py --networks-json spec.json --solver heur+cpsat \
    --cpsat-time-limit 60 --profiled
```

- **Any spec and device model.** Machines are numbered from the spec's `hardware.machines`: `cpu_p` first, then
  `cpu_e`, then any other kinds in the spec's order. K1 team names are unchanged ("0123"). With more than 10 machines,
  team names are '.'-separated ("8.9.10.11").
- **Known limits.** The structure model pairs frame-edge instances by index (instance k - lag), so an edge between
  networks of different rates is not modelled in the block timeline (the subsolve and the checker still enforce the
  workload's own edges). On `examples/solvers/k3_three_net.json` (K3, a 5 Hz -> 50 Hz edge) `heur` finds no structure
  and `heur+cpsat` returns the CP-SAT schedule.
- **Other boards (K3, VENTUNO, FireSim).** Use the same command, with the board's usual environment
  (`XPURT_GEN_ROOT`, `XPURT_CODEGEN_CONTRACT`, ...).
  - Leave `XPURT_PAIR_FACTORS` unset: the factor table and its replay are K1-only.
  - With `heur+cpsat`, steps where the rules find nothing fall back to CP-SAT, so the result is never worse than
    `cpsat`, given the same CP-SAT time limit.
- **Makespan definition.** The caller's `restrict_makespan_to_nonperiodic` is passed through. On mixed periodic +
  aperiodic workloads, the subsolve minimises x's cmax as a secondary objective.
- **Very large specs.** Skip the Gantt PNG: plotting 74k ops takes minutes. See /scratch2/dima/heur_solver/code/run_noplot.py.
- **Concurrent runs.** Run each solve in a private working directory. `run_xpurt_schedule.py` writes
  `schedules/scheduled_<spec>_*.json` relative to the current directory, so two concurrent solves of one spec in one
  directory overwrite each other's files.

## Environment

The full list is in the module docstring. The main settings:

| variable | default | meaning |
|---|---|---|
| `XPURT_HEUR_K` | 16 | structures subsolved per ladder step |
| `XPURT_HEUR_BATCH` | 4 | subsolves run at once. Threads = BATCH x the setting's `subw`. Changes wall time only. |
| `XPURT_HEUR_PORTFOLIO` | interleave-4 + FIXED_SEARCH, det 5 each | JSON list of `{"det", "subw", "interleave", "satp"}` |
| `XPURT_HEUR_DET` / `_SUBW` / `_INTERLEAVE` / `_SATP` | - | a single setting instead of the portfolio |
| `XPURT_HEUR_REPAIR` / `_REPAIR_ROUNDS` | 4 / 2 | co-run repair |
| `XPURT_HEUR_COMBOS` | 2000 | fast-home / migration combinations enumerated at most (memory and time bound) |
| `XPURT_HEUR_LIST_OPS` | 20000 | above this many ops, list timing instead of the CP-SAT subsolve |
| `XPURT_HEUR_FALLBACK` | cpsat | `heur+cpsat` at a step with no passing structure |
| `XPURT_HEUR_LOG` | - | directory for `steps.jsonl` (roles, bounds, structures, every subsolve) |
| `XPURT_HEUR_DUMP` | - | pickles every ladder step's (workload, spec) for offline work |

Subsolve parameters are also usable on their own through the subsolve payload, which `_cpsat_subsolve.py` accepts as
`det_time`, `interleave`, `interleave_batch` and `sat_params`. Enum values are given by name, e.g.
`{"search_branching": "FIXED_SEARCH"}`.
