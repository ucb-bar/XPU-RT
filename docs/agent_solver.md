# Agent structure solver (`--solver agent | agent+cpsat`, opt-in)

`xpu-rt/agent_solver.py` lets an LLM propose the *structure* of a time-triggered table, and leaves every timing
decision to CP-SAT. Each round:

1. XPU-RT serialises the solver instance (one fidelity-ladder step): machines, teams (machine combinations) with
   per-team durations, hand-off costs, releases / windows, op groups, frame edges, per-machine caps and, when set, the
   K1 co-run factor table.
2. One short Claude Code session (`claude --print`, `xpu-rt/claude_code_client.py`) returns a structure proposal in a
   fixed JSON schema: per network / instance / op-group range a fixed team, a rotation over instances, or a short list
   of teams the subsolve may choose from, plus optional time windows; or `give_up`.
3. XPU-RT validates the proposal, times it exactly with a structure-fixed CP-SAT subsolve (`xpu-rt/_cpsat_subsolve.py`,
   soft deadlines so an infeasible structure still reports how late it is) and checks the result: overlap per machine,
   windows, group order, frame edges, per-machine cap, planned misses and, with `XPURT_PAIR_FACTORS`, the K1 co-run
   replay. A naive walker replay with a uniform overrun is reported for information.
4. The score, the violations, per-machine busy time and a short Gantt summary go back in the next round.

The loop stops on a feasible table, the round cap, the dollar budget, `give_up`, or K rounds without improvement.
`agent` returns the best checker-passing table. `agent+cpsat` hands that table to CP-SAT as a hint, so the final solve
can only improve on it. At a step where the agent found nothing feasible, `agent+cpsat` runs the regular `cpsat` path.

Nothing runs unless `--solver agent` or `--solver agent+cpsat` is given; every other solver is unchanged.

## Requirements

- `claude` (Claude Code CLI) on `PATH`, logged in. With `ANTHROPIC_API_KEY` set, the client runs `--bare`. Without it,
  each call is an isolated session that uses the CLI's own login: no tools, no setting sources, no MCP servers, its own
  system prompt, and an empty working directory under `$XPURT_AGENT_RUNS/_cwd`.
- An interpreter with `ortools` for the subsolves (`XPURT_CPSAT_PYTHON`, as for `--solver cpsat`).
- A prompt template (`XPURT_AGENT_PROMPT`). `examples/solvers/agent_prompt_generic.md` works for any board. Its
  placeholders are `{problem}`, `{history}` and `{previous}`; a per-board copy may add board-specific moves.
- A records directory outside the repository (`XPURT_AGENT_RUNS`). It holds prompts, transcripts and caches.

## Invocation

Use the board's usual CP-SAT command line with `--solver agent+cpsat` and the agent settings:

```bash
export XPURT_CPSAT_PYTHON=/path/to/python-with-ortools
export XPURT_AGENT_PROMPT=$PWD/examples/solvers/agent_prompt_generic.md
export XPURT_AGENT_RUNS=$HOME/xpurt_agent_runs          # outside the repo
python scripts/run_xpurt_schedule.py --networks-json spec.json --solver agent+cpsat \
    --cpsat-time-limit 60 --time-limit 60 --profiled \
    --agent-model opus --agent-max-usd 2 --agent-rounds 4 --agent-patience 2
```

`examples/solvers/README.md` has a complete run on an in-repo spec.

## Settings

The CLI flags `--agent-model`, `--agent-max-usd`, `--agent-rounds`, `--agent-patience`, `--agent-prompt` and
`--agent-runs` set the matching variables.

| variable | default | meaning |
|---|---|---|
| `XPURT_AGENT_PROMPT` | (required) | prompt template |
| `XPURT_AGENT_RUNS` | (required) | records, call log, cache |
| `XPURT_AGENT_MODEL` | `opus` | Claude Code model alias or full model id |
| `XPURT_AGENT_MAX_USD` | 5 | hard dollar budget per solve (process). The call that crosses it is kept; no further call goes out |
| `XPURT_AGENT_STEP_USD` | none | budget per ladder step |
| `XPURT_AGENT_ROUNDS` | 6 | proposal rounds per ladder step |
| `XPURT_AGENT_PATIENCE` | 2 | stop a step after K rounds without improvement |
| `XPURT_AGENT_EFFORT` | none | CLI `--effort` |
| `XPURT_AGENT_SUB_S` / `XPURT_AGENT_SUB_WORKERS` | 30 / 4 | subsolve time limit (s) and CP-SAT workers |
| `XPURT_AGENT_CAP` | spec caps | override every machine's cap (default: the util-cap caps per kind (`util_cap.resolve_caps`), tightened by `XPURT_CPSAT_UTILCAP`; none = 1.0) |
| `XPURT_AGENT_NAMING` | `numbers` | team names: machine numbers in the workload's order (`01`, or `8-9` above 10 machines), or `generic`: kind letter + core indices (`X0123`, `A01+X0`) |
| `XPURT_AGENT_KINDS` | `CPU_P=P,CPU_E=E,HTP=H,GPU=G` | kind letters for `generic` naming |
| `XPURT_AGENT_DRY` | off | 1 = write each instance's problem text to `$XPURT_AGENT_RUNS/dry/` and take the regular path (no model call, no cost) |
| `XPURT_AGENT_NO_CACHE` | off | 1 = ignore cached responses |
| `XPURT_AGENT_REP` | none | replicate tag: an independent run with its own cache |
| `XPURT_AGENT_CALL_LOG` | `$XPURT_AGENT_RUNS/calls.jsonl` | per-call log |
| `XPURT_SOLVE_LOCK` | none | flock path held around each CP-SAT subprocess only (never across model calls) |
| `XPURT_PAIR_FACTORS` | none | K1 co-run factor table; its replay becomes part of feasibility (K1 only) |

The team names in a prompt template must match the naming mode. Run with `XPURT_AGENT_DRY=1` first on a new board to
check the problem text.

## Determinism and records

Model calls are not deterministic. Every response is cached under
`$XPURT_AGENT_RUNS/cache/<problem sha>-<model sha>-<prompt sha>[-repN]/roundN.json`, so a rerun of the same spec,
model alias and template replays the cached rounds at no cost, and gives the same table (the subsolves use a fixed
seed). The cache key holds the model *alias*; the resolved model id is recorded per round. To re-solve with a new model
version, set the full model id or `XPURT_AGENT_NO_CACHE=1`. Problem hashes depend on the serialiser, so a cache replays
only on the code version that wrote it.

Each solve writes:

- `calls.jsonl`: one line per model call (model id, input / output / cache tokens, the CLI's own cost, duration);
- `solves/<solve_id>/<step>_<key>/`: `roundN.{prompt,response,feedback}.md`, `problem.txt`, `best_table.json`,
  `best_hint.json`;
- `solves/<solve_id>/solve.json` and one line in `ledger.jsonl` (model ids, prompt sha, cost, tokens, calls, wall time,
  per-step status);
- the same summary in the output schedule's `metadata.agent_solver`.

## Cost

The cost per call is what the Claude Code CLI reports (`total_cost_usd`). With `opus`:

- the in-repo example (57 jobs, 16 machines, 30 teams): one round, about $0.07 (4k prompt tokens, 2k output tokens);
- K1 evaluation workloads (8 harts, tens of networks): median $0.23 per call, 90th percentile $0.49, maximum $0.88.

A solve makes at most `XPURT_AGENT_ROUNDS` calls per ladder step and never starts a call once
`XPURT_AGENT_MAX_USD` is spent.

## Limits

- The agent proposes structure only. Feasibility is decided by the subsolve and the checker, never by the model.
- `XPURT_PAIR_FACTORS` is K1-only: the table and its replay assume CPU_P#0-3 / CPU_E#0-3, and other machines are
  refused.
