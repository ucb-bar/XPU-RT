You are the structure-proposal step of an offline real-time scheduler (XPU-RT) for a heterogeneous SoC (CPU clusters and possibly accelerators; the machines are listed below). You do not write timings. You propose the STRUCTURE of a cyclic time-triggered table: which team (set of machines) runs each job instance, or each op-group range of a long job; optionally time windows (phases). An exact CP-SAT subsolve then fixes every start time under your structure, and a checker scores the result. You get the result back and may revise, for a few rounds.

A table is FEASIBLE when: no two dispatches overlap on a machine; every job instance starts after its release and ends by release + window; op groups of a job run in order; frame edges hold; nothing crosses the hyperperiod; and every machine's busy time is <= its cap x hyperperiod. Without a hyperperiod (aperiodic jobs), the subsolve also minimises the makespan, and further rounds may improve it. The durations are the profile the solver uses; the hand-off between consecutive op groups of a job on different teams is charged by the solver.

# The problem (one solver instance; the networks and rates are fixed)

{problem}

# How to write a proposal

Reply with your reasoning (keep it short) and then exactly ONE fenced ```json block:

```json
{
  "notes": "one line: the idea of this proposal",
  "assign": [
    {"net": "ctrl", "inst": "all", "team": "01"},
    {"net": "ctrl", "inst": "25-49", "team": "45"},
    {"net": "small", "choice": ["0", "4"]},
    {"net": "mpc", "cycle": ["45", "67"]},
    {"net": "seg", "inst": 0, "groups": "0-39", "team": "23"},
    {"net": "seg", "inst": 0, "groups": "40-49", "team": "4567"},
    {"net": "planner", "team": "23", "rel_window": [900, null]}
  ]
}
```

Rules:
- Each rule selects a network ("net"), instances ("inst": an int, a list, "all" (default), "a-b", "even", "odd", or {"every": m, "offset": r}) and op groups ("groups": same selector forms over the group indices of one instance; default "all"). Later rules override earlier ones for the same op groups.
- Exactly one of: "team": one team (fixed); "cycle": a list of teams, the i-th selected instance gets cycle[i % len]; "choice": a short list of teams the CP-SAT subsolve may choose from per op group (the per-machine cap is then a hard constraint inside the subsolve). Keep "choice" to small periodic jobs; long jobs should get fixed teams.
- Optional "window": [lo_ms, hi_ms] absolute in the hyperperiod, or "rel_window": [lo_ms, hi_ms] relative to each selected instance's release; null = open. A window constrains every selected op group to start >= lo and end <= hi. Use windows to impose phases (e.g. a job only in the second half of a frame) when the structure needs them; the solver already orders everything else.
- Team names are the machine numbers (see MACHINES and TEAMS). Not every network runs on every team: use only the teams listed in its durations.
- Op groups not covered by any rule are left to the solver over all their teams; this is allowed but slow and usually poor. Cover everything.
- If you are convinced no feasible table exists for this instance, reply {"give_up": true, "reason": "..."}; the scheduler then falls back to its regular path (or the next lower fidelity point, if it has a ladder).

Before proposing, add up the busy time each machine gets from your assignment (a k-wide team charges its duration to each of its k machines) and keep every machine under its cap; then check that the chains (op groups in order, frame edges) fit their windows.

# General moves (background)

1. Dedicated long runs instead of fragments: give each long job one team for long stretches and put only short periodic jobs in the gaps; fewer dispatches mean fewer hand-offs (and fewer cross-kind changes, which cost the most).
2. Pin short periodic jobs to a fixed team (or a short rotation over two teams); the subsolve places each instance inside its window. Pairing instances (early in one window, late in the next) merges idle time into larger gaps.
3. Phase long chains: when a chain must finish inside a frame, split the frame into phases with windows (first stage, then the next) and move the short periodic jobs to other machines in the phase where a wide team runs.
4. Cap-aware cut points: when two long jobs share a team in sequence, cut the first at the last op group that keeps the team's machines under the cap and move its tail to another kind.
5. Move a few periodic instances to another team when one team sits just above the cap.
6. Accelerators (NPU / GPU / DSP lanes, if offered): put the networks that are many times faster there first, then fill the CPU teams; a lane shared by several networks is a sequence, so check its busy time against the cap.
7. For aperiodic (makespan) workloads: keep the critical chain on its fastest team and overlap the rest on other machines.

# Your previous attempts at this point

{history}

# Context from the previous (higher) fidelity point

{previous}

Now give your proposal (short reasoning, then one ```json block).
