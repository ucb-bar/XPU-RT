"""Runtime of a fidelity schedule: the XPU-RT walker semantics plus deadline-aware truncation.

The offline schedule (fidelity.schedule) is a table per lane: dispatches in start order, each gated at its planned
start, with data dependencies. The walker repeats the table every hyperperiod. Actual durations differ from the plan
(variability, co-runner bursts, memory slowdown), so a job may not finish by its deadline. Policies at run time:

  overrun   run every job at its planned level; late jobs finish late and delay what follows (no guarantee).
  shed      drop a job at its first dispatch if its planned WCET no longer fits before the deadline (the usual
            deadline-guarantee mechanism: a dropped detector frame / a held MPC command); never late by design,
            except that a running job is not aborted.
  truncate  degrade instead of shed: an anytime job runs its mandatory part and then only the increments whose WCET
            still fits before the deadline; a restart job starts at the highest level <= its planned level whose WCET
            fits (it falls back to the mandatory level, which the offline schedule guarantees). Decisions are taken
            only at dispatch boundaries, from a WCET table and the current time (one compare per decision).

Mode switches (state-dependent mode table): the level of each job comes from the mode active at its release.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from fidelity import FidelityTask, INF, Platform, Schedule


@dataclass
class Dispatch:
    lane: str
    task: str
    inst: int                      # instance within the hyperperiod
    part: int                      # anytime: 0 = mandatory, k = increment k; restart: segment index
    nparts: int
    start: float                   # planned start (gate), relative to the hyperperiod
    release: float
    deadline: float
    unit: str
    deps: list[int] = field(default_factory=list)    # indices into the table (same hyperperiod)


def table_from_schedule(s: Schedule, tasks: list[FidelityTask], platform: Platform) -> list[Dispatch]:
    by = {t.name: t for t in tasks}
    wl = s.workload
    op_job = {}
    for j in s.jobs:
        for p, i in enumerate(j.op_idx):
            op_job[i] = (j, p)
    rows = []
    idx_of = {id(op): i for i, op in enumerate(wl.operations)}
    for i, op in enumerate(wl.operations):
        j, p = op_job[i]
        c = int(np.argmax(s.alpha[i]))
        u = s.combo_units[c]
        rows.append((float(s.t[i]), i, Dispatch(platform.unit_lane[u], j.task, j.inst, p, len(j.op_idx), float(s.t[i]),
                                                 j.release, j.deadline, u.split(".", 1)[1],
                                                 [idx_of[id(q)] for q in op.predecessors])))
    rows.sort(key=lambda r: (r[0], r[1]))
    remap = {r[1]: k for k, r in enumerate(rows)}
    out = []
    for _, _, d in rows:
        d.deps = [remap[x] for x in d.deps]
        out.append(d)
    return out


@dataclass
class Overload:
    burst_rate_hz: float = 0.0         # Poisson arrivals of a co-runner burst on `lane`
    burst_ms: float = 0.0
    burst_lane: str = "h0"
    slowdown: float = 1.0              # multiplicative slowdown during slow windows (memory contention)
    slow_frac: float = 0.0             # fraction of time inside slow windows
    slow_window_ms: float = 200.0
    jitter: float = 0.03               # lognormal sigma of per-dispatch durations


@dataclass
class SimStats:
    policy: str
    jobs: dict = field(default_factory=dict)        # task -> counts
    value: float = 0.0
    value_max: float = 0.0
    lateness: list = field(default_factory=list)

    def summary(self):
        out = dict(policy=self.policy, value=self.value, value_frac=self.value / max(1e-9, self.value_max))
        for t, c in self.jobs.items():
            n = max(1, c["n"])
            out[t] = dict(n=c["n"], miss=c["miss"] / n, shed=c["shed"] / n, degraded=c["degraded"] / n,
                          mean_level=c["lvl_sum"] / max(1, c["n"] - c["shed"]))
        return out


def _downstream(tasks):
    """task -> list of same-instance successors (transitively), for the chain-aware effective deadline."""
    succ = {t.name: [] for t in tasks}
    for t in tasks:
        for d in t.deps:
            if d in succ:
                succ[d].append(t.name)
    out = {}
    def walk(n, acc):
        for s_ in succ[n]:
            if s_ not in acc:
                acc.append(s_); walk(s_, acc)
        return acc
    for t in tasks:
        out[t.name] = walk(t.name, [])
    return out


def simulate(tasks: list[FidelityTask], mode_tables: dict, mode_of_time, values, platform: Platform, policy: str,
             n_hyper: int = 200, overload: Overload | None = None, seed: int = 0, wcet_margin: float = 1.0,
             bursts: list | None = None, burst_ms: float | None = None):
    """mode_tables: mode -> (levels dict, table list[Dispatch], hyperperiod); every mode has the same hyperperiod.
    The mode is sampled at each hyperperiod start and that mode's table and levels are walked.
    mode_of_time(t_ms) -> mode name. values: fidelity.ValueTable. Returns SimStats. `bursts` (absolute ms) and
    `burst_ms` replace the Poisson co-runner of `overload` with an explicit trace (for replaying a FireSim run).

    Decisions use an effective deadline = job deadline - mandatory WCET of its same-instance successors (so degrading
    the detector leaves room for its post-processing). A job whose predecessor job was shed is shed too. Value is
    credited to the knob task only if the job and all its successors finish on time."""
    ov = overload or Overload()
    rng = np.random.default_rng(seed)
    by = {t.name: t for t in tasks}
    down = _downstream(tasks)
    modes = list(mode_tables)
    hp = mode_tables[modes[0]][2]
    st = SimStats(policy)
    for t in tasks:
        st.jobs[t.name] = dict(n=0, miss=0, shed=0, degraded=0, lvl_sum=0)
    T_end = n_hyper * hp
    if bursts is not None:
        bursts = list(bursts); ov.burst_ms = burst_ms if burst_ms is not None else ov.burst_ms
    else:
        bursts = []
    if bursts == [] and ov.burst_rate_hz > 0:
        t = rng.exponential(1000.0 / ov.burst_rate_hz)
        while t < T_end:
            bursts.append(t); t += rng.exponential(1000.0 / ov.burst_rate_hz)
    slow = set()
    if ov.slow_frac > 0:
        for w in range(int(T_end // ov.slow_window_ms) + 1):
            if rng.random() < ov.slow_frac:
                slow.add(w)
    slow_at = lambda t: ov.slowdown if int(t // ov.slow_window_ms) in slow else 1.0
    lane_free = {l: 0.0 for l in platform.lanes}
    bi = 0

    def wc(task, lvl, u):
        return by[task].cost(lvl, u) * wcet_margin

    for h in range(n_hyper):
        base = h * hp
        m = mode_of_time(base)
        levels, tab0 = mode_tables[m][0], mode_tables[m][1]
        jstate = {}
        end = [0.0] * len(tab0)
        for k, d0 in enumerate(tab0):
            key = (d0.task, d0.inst)
            T_ = by[d0.task]
            if key not in jstate:
                plan = T_.fixed_level if T_.fixed_level is not None else levels.get(d0.task, 0)
                jstate[key] = dict(plan=plan, level=None, shed=False, end=None, dl=base + d0.deadline, decided=False)
            js = jstate[key]
            lane, u = d0.lane, d0.unit
            ready = max(base + d0.start, lane_free[lane])
            for dep in d0.deps:
                ready = max(ready, end[dep])
            while bi < len(bursts) and bursts[bi] <= ready and ov.burst_lane == lane:
                ready = max(ready, bursts[bi]) + ov.burst_ms; bi += 1
            if not js["decided"]:
                js["decided"] = True
                if any(jstate.get((p, d0.inst), {}).get("shed") for p in T_.deps) and policy != "overrun":
                    js["shed"] = True
                else:
                    # mandatory WCET of the successors (their unit = the one this mode's table uses)
                    tail = 0.0
                    for s_ in down[d0.task]:
                        du = next((d.unit for d in tab0 if d.task == s_ and d.inst == d0.inst), None)
                        if du is not None:
                            tail += wc(s_, by[s_].fixed_level or 0, du)
                    edl = js["dl"] - tail
                    js["edl"] = edl
                    if policy == "shed":
                        if ready + wc(d0.task, js["plan"], u) > edl:
                            js["shed"] = True
                        else:
                            js["level"] = js["plan"]
                    elif policy == "truncate":
                        if T_.kind == "anytime":
                            js["level"] = 0 if ready + wc(d0.task, 0, u) <= edl else None
                        else:
                            lvl = js["plan"]
                            while lvl > 0 and ready + wc(d0.task, lvl, u) > edl:
                                lvl -= 1
                            js["level"] = lvl if ready + wc(d0.task, lvl, u) <= edl else None
                        if js["level"] is None:
                            js["shed"] = True
                    else:
                        js["level"] = js["plan"] if T_.kind != "anytime" else 0
            if js["shed"]:
                end[k] = ready; continue
            if T_.kind == "anytime" and d0.nparts == 1:
                # one contiguous dispatch: mandatory, then increments while the next one fits (in-loop check)
                tnow = ready
                sl = slow_at(ready)
                for p in range(0, js["plan"] + 1):
                    inc = T_.increment(p, u)
                    if p > 0 and policy == "truncate" and tnow + inc * wcet_margin > js["edl"]:
                        break
                    tnow += inc * math.exp(rng.normal(0, ov.jitter)) * sl
                    js["level"] = p
                end[k] = tnow; lane_free[lane] = tnow; js["end"] = tnow
                continue
            if T_.kind == "anytime":
                if d0.part > js["plan"]:
                    end[k] = ready; continue
                if d0.part > 0:
                    inc = T_.increment(d0.part, u) * wcet_margin
                    if policy == "truncate" and ready + inc > js["edl"]:
                        end[k] = ready; continue
                    js["level"] = d0.part
                dur = T_.increment(d0.part, u)
            else:
                lvl = js["level"]
                seg = T_.levels[lvl].segments.get(u)
                frac = seg[d0.part] if seg and d0.part < len(seg) else (1.0 if d0.part == 0 else 0.0)
                dur = T_.cost(lvl, u) * frac
            if dur <= 0:
                end[k] = ready; continue
            dur *= math.exp(rng.normal(0, ov.jitter)) * slow_at(ready)
            fin = ready + dur
            end[k] = fin; lane_free[lane] = fin; js["end"] = fin
        # accounting
        ok = {}
        for key, js in jstate.items():
            ok[key] = (not js["shed"]) and js["end"] is not None and js["end"] <= js["dl"] + 1e-9
        for (task, inst), js in jstate.items():
            c = st.jobs[task]; c["n"] += 1
            T_ = by[task]
            if T_.fixed_level is None:
                st.value_max += values.weighted(task, js["plan"], m)
            if js["shed"]:
                c["shed"] += 1; continue
            lvl = js["level"] or 0
            c["lvl_sum"] += lvl
            if lvl < js["plan"]:
                c["degraded"] += 1
            if not ok[(task, inst)]:
                c["miss"] += 1
                if js["end"] is not None:
                    st.lateness.append(js["end"] - js["dl"])
                continue
            if T_.fixed_level is None and all(ok.get((s_, inst), True) for s_ in down[task]):
                st.value += values.weighted(task, lvl, m)
    return st
