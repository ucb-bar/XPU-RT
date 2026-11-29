"""Fidelity as a scheduling lever: imprecise-computation tasks (mandatory + optional parts) for XPU-RT.

Model (Liu & Lin imprecise computation, anytime algorithms):

* A :class:`FidelityTask` has ordered levels 0..K (level 0 = the mandatory part: narrowest detector width, minimum
  ADMM iterations). Higher levels are never worse (nested / anytime variants sharing one weight set).
  - ``kind="anytime"``: level l+1 = level l plus one optional increment that refines the result in place (ADMM
    iterations). The runtime may stop after any completed increment.
  - ``kind="restart"``: the level is chosen when the job is released and the job runs that variant from scratch
    (a plain slimmable / multi-resolution net: a wider net does not reuse the narrower net's activations).
* Each level has a cost per unit option (ms; from the SoC cost table) and a value per operating mode (from the
  closed-loop value table the simulator supplies; a placeholder concave curve until then).
* Offline, per mode: :func:`allocate` chooses one level per task maximising the summed weighted value subject to
  the XPU-RT schedule meeting every window (water-filling over marginal value per marginal lane time, each step
  checked with the XPU-RT list scheduler on the hyperperiod). With concave value curves the greedy order is the
  optimal order of the fractional problem; :func:`allocate_exact` (exhaustive over level vectors) checks it on
  small task sets.
* :func:`build_mode_table` runs the allocation for every mode; switching modes changes only which level a job
  runs (shared weights, no reload), at the next release of each task.
* At runtime (see fidelity_runtime.py), a job that would miss its deadline is degraded instead of shed: anytime
  tasks stop at the last increment that fits, restart tasks start at the widest level whose WCET still fits.

Times are in ms throughout.
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from workload import Operation, Workload

INF = 1e9
PLAN_MARGIN = 1.0      # offline schedules plan with WCET x this factor (headroom for runtime variability)
SPLIT_ANYTIME = True   # False: an anytime job is one dispatch (its increments run back to back, checked in-loop)


# ----------------------------------------------------------------------------------------------------- task model
@dataclass
class Level:
    name: str
    cost_ms: dict[str, float]          # unit option name -> WCET (ms) of the whole level (anytime: cumulative)
    segments: dict[str, list[float]] = field(default_factory=dict)   # unit -> per-dispatch cost fractions (layers)


@dataclass
class FidelityTask:
    name: str
    period_ms: float
    deadline_ms: float
    levels: list[Level]
    kind: str = "restart"               # "restart" | "anytime"
    offset_ms: float = 0.0
    deps: list[str] = field(default_factory=list)   # same-instance predecessors (by task name), same period
    fixed_level: int | None = None      # tasks without a fidelity knob: always this level (0)
    unit: str | None = None             # pin the implementation (e.g. "saturn"); None = fastest per level

    def cost(self, level: int, unit: str) -> float:
        return self.levels[level].cost_ms.get(unit, INF)

    def increment(self, level: int, unit: str) -> float:
        """Cost of going from level-1 to level on `unit` (anytime: the optional increment; restart: the delta)."""
        if level == 0:
            return self.cost(0, unit)
        a, b = self.cost(level, unit), self.cost(level - 1, unit)
        return INF if (a >= INF / 2 or b >= INF / 2) else a - b

    def unit_for(self, level: int) -> str:
        """Implementation used for this task: the pinned one, else the fastest at this level. All dispatches of one
        job use the same implementation (a net's layers or an ADMM's iterations do not switch engines mid-job)."""
        if self.unit is not None:
            return self.unit
        c = self.levels[level].cost_ms
        return min(c, key=c.get)

    @property
    def units(self) -> list[str]:
        u = []
        for lv in self.levels:
            for k in lv.cost_ms:
                if k not in u:
                    u.append(k)
        return u


@dataclass
class Platform:
    """Lanes (one per hart) and which unit options run on which lane. A unit option 'h0.gemmini' runs on lane 'h0'."""
    lanes: list[str]
    unit_lane: dict[str, str]


def single_tile_platform() -> Platform:
    """One hart with Rocket + Saturn + Gemmini (XpurtFsBase; hart 0 of the dual image): every task shares one lane."""
    return Platform(lanes=["h0"], unit_lane={f"h0.{u}": "h0" for u in ("gemmini", "gemmini_only", "saturn", "rocket")})


def dual_tile_platform() -> Platform:
    units = {}
    for h in ("h0", "h1"):
        for u in ("gemmini", "gemmini_only", "saturn", "rocket"):
            units[f"{h}.{u}"] = h
    return Platform(lanes=["h0", "h1"], unit_lane=units)


# ----------------------------------------------------------------------------------------------------- values
class ValueTable:
    """value(task, level, mode) in [0, 1] per task, weighted per mode.

    JSON format (sim agent): {"modes": {mode: {"weight": {task: w}, "prob": p}},
                              "values": {task: {mode_or_"*": [v_0, ..., v_K]}}}
    Missing tasks/modes fall back to the placeholder concave curve over the level's relative cost."""

    def __init__(self, tasks: list[FidelityTask], spec: dict | None = None, ref_unit: dict[str, str] | None = None):
        self.tasks = {t.name: t for t in tasks}
        self.spec = spec or {}
        self.ref_unit = ref_unit or {}

    @classmethod
    def from_json(cls, tasks, path, ref_unit=None):
        return cls(tasks, json.load(open(path)), ref_unit)

    def modes(self) -> list[str]:
        return list(self.spec.get("modes", {"nominal": {}}).keys())

    def weight(self, task: str, mode: str) -> float:
        return float(self.spec.get("modes", {}).get(mode, {}).get("weight", {}).get(task, 1.0))

    def placeholder(self, task: str, level: int) -> float:
        """Concave in compute: v = sqrt(c_l / c_K) (ordered, diminishing returns); level 0 keeps a floor."""
        t = self.tasks[task]
        u = self.ref_unit.get(task) or min(t.levels[-1].cost_ms, key=t.levels[-1].cost_ms.get)
        c = [t.cost(l, u) for l in range(len(t.levels))]
        return math.sqrt(c[level] / c[-1]) if c[-1] > 0 else 1.0

    def value(self, task: str, level: int, mode: str) -> float:
        vt = self.spec.get("values", {}).get(task)
        if vt is not None:
            row = vt.get(mode, vt.get("*"))
            if row is not None:
                return float(row[min(level, len(row) - 1)])
        return self.placeholder(task, level)

    def weighted(self, task, level, mode):
        return self.weight(task, mode) * self.value(task, level, mode)


# ----------------------------------------------------------------------------------------------------- XPU-RT bridge
@dataclass
class Job:
    task: str
    inst: int
    release: float
    deadline: float
    op_idx: list[int]                   # ops of this job in the workload (anytime: mandatory then increments)


def build_workload(tasks: list[FidelityTask], levels: dict[str, int], platform: Platform,
                   hyperperiod: float | None = None, split_anytime: bool = True, margin: float = 1.0):
    """XPU-RT Workload over one hyperperiod for the given level per task.

    Machine combinations = one per (lane, unit option) pair, so XPU-RT picks the implementation and the hart; copies
    on one lane overlap and serialise. Restart tasks give one op (cost of the chosen level). Anytime tasks give a
    chain mandatory -> increment_1 -> ... -> increment_l (split_anytime) so the schedule exposes the optional parts
    as separate dispatches with the job's window. Returns (workload, jobs, combo_units)."""
    if hyperperiod is None:
        hyperperiod = float(np.lcm.reduce([int(round(t.period_ms * 1000)) for t in tasks])) / 1000.0
    combos, combo_units = [], []
    for u, lane in platform.unit_lane.items():
        combos.append([lane]); combo_units.append(u)
    ops, jobs, names = [], [], []
    by_task_inst: dict[tuple[str, int], Job] = {}
    order = _topo(tasks)
    for t in order:
        lvl = t.fixed_level if t.fixed_level is not None else levels.get(t.name, 0)
        n = int(round(hyperperiod / t.period_ms))
        for k in range(n):
            rel = t.offset_ms + k * t.period_ms
            dl = rel + t.deadline_ms
            if t.kind == "anytime" and split_anytime:
                parts = [0] + list(range(1, lvl + 1))
            else:
                seg = t.levels[lvl].segments
                nseg = max([len(v) for v in seg.values()] or [1])
                parts = [("seg", s_) for s_ in range(nseg)]
            idxs, prev = [], None
            ju = t.unit_for(lvl)
            for p in parts:
                if isinstance(p, tuple):
                    s_ = p[1]
                    pt = []
                    for u in combo_units:
                        un = u.split(".", 1)[1]
                        fr = t.levels[lvl].segments.get(un)
                        c_ = t.cost(lvl, un)
                        if un != ju or c_ >= INF / 2:
                            pt.append(INF)
                        elif fr is None:      # unit without a layer split: whole level in segment 0
                            pt.append(c_ if s_ == 0 else 0.0)
                        else:
                            pt.append(c_ * fr[s_] if s_ < len(fr) else 0.0)
                    nm = f"{t.name}#{k}:L{lvl}" + (f".{s_}" if len(parts) > 1 else "")
                else:
                    pt = [t.increment(p, u.split(".", 1)[1]) if u.split(".", 1)[1] == ju else INF for u in combo_units]
                    nm = f"{t.name}#{k}:{'M' if p == 0 else 'O%d' % p}"
                preds = []
                if prev is not None:
                    preds.append(ops[prev])
                elif t.deps:
                    for d in t.deps:
                        j = by_task_inst.get((d, k))
                        if j is not None:
                            preds.append(ops[j.op_idx[-1]])
                pt = [x * margin if x < INF / 2 else INF for x in pt]
                op = Operation(processing_times=pt, predecessors=preds, operation_id=len(ops), operation_name=nm,
                               job_id=f"{t.name}#{k}", min_start_t=rel, max_end_t=dl)
                ops.append(op); idxs.append(len(ops) - 1); prev = len(ops) - 1
            j = Job(t.name, k, rel, dl, idxs)
            jobs.append(j); by_task_inst[(t.name, k)] = j
            names.append(f"{t.name}#{k}")
    tt = np.zeros((len(platform.lanes), len(platform.lanes)))
    wl = Workload(ops, platform.lanes, tt, job_names=names, machine_combinations=combos)
    return wl, jobs, combo_units


def _topo(tasks):
    by = {t.name: t for t in tasks}
    seen, out = set(), []

    def visit(t):
        if t.name in seen:
            return
        seen.add(t.name)
        for d in t.deps:
            if d in by:
                visit(by[d])
        out.append(t)
    for t in tasks:
        visit(t)
    return out


@dataclass
class Schedule:
    feasible: bool
    t: np.ndarray
    alpha: np.ndarray
    workload: Workload
    jobs: list[Job]
    combo_units: list[str]
    lateness: float                     # max(end - window end) over ops (<= 0 when feasible)
    lane_util: dict[str, float]


def schedule(tasks, levels, platform, solver: str = "greedy_reserved", hyperperiod=None, margin=None) -> Schedule:
    import greedy_scheduler as G
    wl, jobs, cu = build_workload(tasks, levels, platform, hyperperiod, split_anytime=SPLIT_ANYTIME,
                                  margin=PLAN_MARGIN if margin is None else margin)
    fn = {"greedy": G.greedy_schedule, "greedy_periodic": G.greedy_periodic_schedule,
          "greedy_reserved": G.greedy_reserved_schedule}[solver]
    t, alpha = fn(wl)
    late = -INF
    busy = {l: 0.0 for l in platform.lanes}
    for i, op in enumerate(wl.operations):
        c = int(np.argmax(alpha[i]))
        d = op.processing_times[c]
        if d >= INF / 2:
            late = INF
        late = max(late, t[i] + d - op.max_end_t)
        busy[platform.unit_lane[cu[c]]] += d
    hpd = hyperperiod or float(np.lcm.reduce([int(round(x.period_ms * 1000)) for x in tasks])) / 1000.0
    util = {l: busy[l] / hpd for l in busy}
    return Schedule(late <= 1e-6, t, alpha, wl, jobs, cu, late, util)


# ----------------------------------------------------------------------------------------------------- allocation
@dataclass
class Allocation:
    mode: str
    levels: dict[str, int]
    value: float
    schedule: Schedule
    steps: list[tuple[str, int, float, float]]     # accepted increments: (task, level, d_value, d_lane_ms)


def _min_lane_cost(t: FidelityTask, level: int) -> float:
    return min(t.levels[level].cost_ms.values())


def allocate(tasks, values: ValueTable, mode: str, platform: Platform, solver="greedy_reserved",
             max_level: dict[str, int] | None = None) -> Allocation:
    """Water-filling: start at every task's mandatory level (must be schedulable), then repeatedly take the optional
    increment with the largest weighted marginal value per unit of lane time per period (d_value / (d_cost / T)),
    keeping it only if the XPU-RT schedule of the hyperperiod still meets every window. A task whose next increment
    does not fit is closed (with concave values its later increments have lower density anyway)."""
    lv = {t.name: 0 for t in tasks if t.fixed_level is None}
    s = schedule(tasks, lv, platform, solver)
    if not s.feasible:
        raise ValueError(f"mode {mode}: mandatory parts are not schedulable (lateness {s.lateness:.3f} ms)")
    steps, closed = [], set()
    cap = max_level or {}
    while True:
        cands = []
        for t in tasks:
            if t.fixed_level is not None or t.name in closed:
                continue
            l = lv[t.name] + 1
            if l >= len(t.levels) or l > cap.get(t.name, len(t.levels)):
                continue
            dv = values.weighted(t.name, l, mode) - values.weighted(t.name, l - 1, mode)
            dc = max(1e-9, (_min_lane_cost(t, l) - _min_lane_cost(t, l - 1)) / t.period_ms)
            cands.append((dv / dc, dv, dc, t.name, l))
        if not cands:
            break
        cands.sort(reverse=True)
        _, dv, dc, name, l = cands[0]
        if dv <= 0:
            closed.add(name); continue
        trial = dict(lv); trial[name] = l
        s2 = schedule(tasks, trial, platform, solver)
        if s2.feasible:
            lv, s = trial, s2
            steps.append((name, l, dv, dc))
        else:
            closed.add(name)
    val = sum(values.weighted(t.name, lv.get(t.name, t.fixed_level or 0), mode) for t in tasks)
    return Allocation(mode, lv, val, s, steps)


def allocate_exact(tasks, values: ValueTable, mode: str, platform: Platform, solver="greedy_reserved",
                   limit: int = 20000) -> Allocation:
    """Exhaustive search over level vectors (small task sets only), same feasibility test. For checking `allocate`."""
    free = [t for t in tasks if t.fixed_level is None]
    space = [range(len(t.levels)) for t in free]
    n = int(np.prod([len(r) for r in space]))
    if n > limit:
        raise ValueError(f"{n} level vectors > limit {limit}")
    best = None
    for vec in itertools.product(*space):
        lv = {t.name: l for t, l in zip(free, vec)}
        val = sum(values.weighted(t.name, lv.get(t.name, t.fixed_level or 0), mode) for t in tasks)
        if best is not None and val <= best[0]:
            continue
        s = schedule(tasks, lv, platform, solver)
        if s.feasible:
            best = (val, lv, s)
    if best is None:
        raise ValueError("no feasible level vector")
    return Allocation(mode, best[1], best[0], best[2], [])


def best_static(tasks, values: ValueTable, platform: Platform, mode_probs: dict[str, float], solver="greedy_reserved"):
    """The best single (mode-independent) allocation for the mode mix: water-filling on the expected weighted value
    (the baseline the state-dependent mode table is compared against at equal schedulability)."""
    class _Mix(ValueTable):
        def weighted(self, task, level, mode):
            return sum(p * values.weighted(task, level, m) for m, p in mode_probs.items())
    mix = _Mix(tasks, values.spec, values.ref_unit)
    return allocate(tasks, mix, "mix", platform, solver)


def build_mode_table(tasks, values: ValueTable, platform: Platform, solver="greedy_reserved") -> dict[str, Allocation]:
    return {m: allocate(tasks, values, m, platform, solver) for m in values.modes()}


def mode_table_json(table: dict[str, Allocation], tasks) -> dict:
    """Serialisable mode table for the runtime: mode -> {task: level, unit per job from the schedule}."""
    out = {}
    for m, a in table.items():
        units = {}
        s = a.schedule
        for j in s.jobs:
            u = [s.combo_units[int(np.argmax(s.alpha[i]))] for i in j.op_idx]
            units[f"{j.task}#{j.inst}"] = dict(start_ms=[float(s.t[i]) for i in j.op_idx], unit=u, release=j.release,
                                               deadline=j.deadline)
        out[m] = dict(levels=a.levels, value=a.value, lane_util=s.lane_util, jobs=units)
    return out


# ----------------------------------------------------------------------------------------------------- loading
def tasks_from_cost_table(spec: dict, cost_table: dict, f_hz: float) -> list[FidelityTask]:
    """spec: {"tasks": [{"name", "period_ms", "deadline_ms", "kind", "deps", "offset_ms",
                         "levels": [{"name", "variants": {unit: "task|variant|unit-key"}}]}]}
    Unit keys in `variants` are lane-free ('gemmini', 'saturn', ...); the platform maps them to h0./h1. copies."""
    look = cost_table["lookup"]
    ent = {f"{e['task']}|{e['variant']}|{e['unit']}": e for e in cost_table["entries"]}
    out = []
    for ts in spec["tasks"]:
        levels = []
        for lv in ts["levels"]:
            c, seg = {}, {}
            for unit, key in lv["variants"].items():
                if isinstance(key, (int, float)):
                    c[unit] = float(key)                            # ms
                elif key.startswith("cycles:"):
                    c[unit] = float(key[7:]) / f_hz * 1e3
                else:
                    c[unit] = look[key] / f_hz * 1e3
                    lf = ent[key].get("layer_frac")
                    if lf and ts.get("split_layers", True):
                        seg[unit] = [x for _, x in lf]
            levels.append(Level(lv["name"], c, seg))
        out.append(FidelityTask(ts["name"], ts["period_ms"], ts.get("deadline_ms", ts["period_ms"]), levels,
                                ts.get("kind", "restart"), ts.get("offset_ms", 0.0), ts.get("deps", []),
                                ts.get("fixed_level"), ts.get("unit")))
    return out


def rate_option_tasks(tasks, chain=("det", "decode", "pnp"), period_mult=1, det_level=None, skip=False, fixed=None):
    """Task set of one per-mode (width, period) option: the perception chain's period and deadline scaled by period_mult
    (the detector runs every period_mult-th frame), the detector width fixed at det_level, or the chain removed (skip).
    fixed: {task: level} for the other tasks (e.g. {"mpc": 0}). Used by scripts/fid_sched_rate.py (per-mode detector rate
    with min-utilisation / background-value objectives)."""
    import copy
    out = []
    for t in tasks:
        t = copy.deepcopy(t)
        if t.name in chain:
            if skip:
                continue
            t.period_ms *= period_mult; t.deadline_ms *= period_mult
            if t.name == chain[0] and det_level is not None:
                t.fixed_level = det_level
        if fixed and t.name in fixed:
            t.fixed_level = fixed[t.name]
        if skip:
            t.deps = [d for d in t.deps if d not in chain]
        out.append(t)
    return out
