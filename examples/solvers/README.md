# Solver preview example

`k3_three_net.json` is a small periodic workload on the SpacemiT K3 device model: 8 X100 cores (`cpu_p`) and 8 A100
cores (`cpu_e`). Every network instance is one dispatch that may take 1, 2, 4 or 8 aligned cores of one kind. The
profiles are board measurements from `data/k3_stacks_gen`. The three networks are chained by frame edges:

| network | rate | window | instances per 1000 ms |
|---|---|---|---|
| `clipseg` (segmentation) | 2 Hz | 500 ms | 2 |
| `viplanner` (path planner) | 5 Hz | 200 ms | 5 |
| `loco` (locomotion policy) | 50 Hz | 20 ms | 50 |

The spec sets a per-core utilisation cap of 0.91 (`hardware.util_cap`) and turns the codegen contract off, so the
example needs nothing outside this repository.

## Run

From the repository root, with `python` an interpreter that has the XPU-RT requirements and `ortools`:

```bash
X=$PWD                                          # this checkout
SPEC=$X/examples/solvers/k3_three_net.json
export XPURT_GEN_ROOT=$X/data/k3_stacks_gen
export XPURT_CPSAT_PYTHON=$(which python)
export XPURT_CPSAT_UTILCAP=0.91,1000            # the cap inside the CP-SAT solve as well
mkdir -p /tmp/xpurt_example/schedules /tmp/xpurt_example/plots && cd /tmp/xpurt_example

# baseline
python $X/scripts/run_xpurt_schedule.py --networks-json $SPEC --solver cpsat \
    --cpsat-time-limit 30 --time-limit 30 --profiled

# agent + CP-SAT (one model call, about $0.07 with opus; a rerun replays the cache at no cost)
XPURT_AGENT_PROMPT=$X/examples/solvers/agent_prompt_generic.md XPURT_AGENT_RUNS=$HOME/xpurt_agent_runs \
python $X/scripts/run_xpurt_schedule.py --networks-json $SPEC --solver agent+cpsat \
    --cpsat-time-limit 30 --time-limit 30 --profiled --agent-max-usd 1 --agent-rounds 2 --agent-patience 1

# the same without any model call: write the agent's problem text, then solve with CP-SAT
XPURT_AGENT_DRY=1 XPURT_AGENT_PROMPT=$X/examples/solvers/agent_prompt_generic.md XPURT_AGENT_RUNS=$HOME/xpurt_agent_runs \
python $X/scripts/run_xpurt_schedule.py --networks-json $SPEC --solver agent+cpsat \
    --cpsat-time-limit 30 --time-limit 30 --profiled

# rule-based structures + CP-SAT (preliminary; see below)
XPURT_HEUR_BATCH=1 python $X/scripts/run_xpurt_schedule.py --networks-json $SPEC --solver heur+cpsat \
    --cpsat-time-limit 30 --time-limit 30 --profiled

# CP-SAT opt-ins on the same spec
XPURT_CPSAT_PHASE=20:5 python $X/scripts/run_xpurt_schedule.py --networks-json $SPEC --solver cpsat \
    --cpsat-time-limit 30 --time-limit 30 --profiled
XPURT_CPSAT_WARM=best XPURT_CPSAT_HINTS=schedules/scheduled_k3_three_net_agent_cpsat_profiled.json \
python $X/scripts/run_xpurt_schedule.py --networks-json $SPEC --solver cpsat \
    --cpsat-time-limit 30 --time-limit 30 --profiled
```

Each run writes `schedules/scheduled_k3_three_net_<solver>_profiled.json`, its plot under `plots/`, and the cap
record `<schedule>.util_cap.json`. Run concurrent solves in separate directories.

## What to expect

Every arm finishes in a few seconds on a workstation and meets every window (`periodic window misses=0`,
`UTILCAP status=within_cap`):

- `cpsat`: optimal under its makespan objective; peak core utilisation 0.78.
- `agent+cpsat`: the first proposal passes the checker (long jobs on whole clusters, `loco` on fixed 2- and 4-core
  teams); the CP-SAT solve from that hint keeps it, peak core utilisation 0.66.
- `heur+cpsat`: the rules find no structure on this spec, so it returns the `cpsat` schedule. The heuristic was tuned
  on K1 workloads and does not yet model edges between networks of different rates.
- `XPURT_CPSAT_PHASE=20:5`: release phases 0-20 ms on a 5 ms grid for every periodic network; CP-SAT keeps them at 0
  here.
- `XPURT_CPSAT_HINTS`: the agent table joins the warm-start candidates (57/57 ops placed from it).
