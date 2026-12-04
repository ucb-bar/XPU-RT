"""Periodic-pin solver (opt-in: `--solver periodic_pin`).

Each PERIODIC network is pinned whole to one core: one affinity decision per periodic
network, shared by all of its instances and dispatches. Every instance runs phase-locked
on that core from its release, its dispatches back to back (as the list schedulers place a
periodic instance). What remains is a small problem: the aperiodic dispatches on the
residual capacity, each on any combination whose profile exists, with precedence, never
overlapping the pinned periodic blocks. A dispatch longer than a pinned network's free slot
therefore cannot go on that core while the network is active.

Why: on a cell such as FireSim fs_bimodal_hetero (mlp_control_sa at P = 0.09 ms x 10,653
instances next to a 176-dispatch yolov8), the full model has ~75k operations. List
schedulers split every periodic instance over both cores and leave no free slot long
enough for any yolov8 dispatch, and CP-SAT on the full model finds no plan in an hour.
Pinning fixes the periodic part up front, so the solver only sees the aperiodic dispatches
plus the affinity choice.

Algorithm:
  1. Pin candidates per periodic network: singleton combinations on which every dispatch
     of the network has a real (not priced-out, not unsupported-penalty) profile.
  2. For each affinity tuple (cross product over periodic networks): place every instance
     at its release on its core (dispatches back to back), count window misses, and merge
     the busy blocks per machine.
  3. Aperiodic part: an insertion-based HEFT list schedule on the residual capacity gives a
     hint and an upper bound; CP-SAT (fixed intervals for the pinned blocks, optional
     intervals per option) minimises the aperiodic makespan, then minimises hand-offs at
     that makespan. Affinities whose critical-path lower bound cannot beat the incumbent
     are skipped.
  4. Rank affinities by (periodic misses, aperiodic makespan, all-ops end); return the best.

Returns (t, alpha) like every other solver; the provenance (per-affinity results, model
size, wall times) goes to `LAST_RESULT`.

Env:
  XPURT_PIN_APERIODIC   cpsat (default) | list (hint only, no CP-SAT)
  XPURT_PIN_PHASE2_S    hand-off minimisation time limit, s (default 30; 0 = off)
  XPURT_PIN_AFFINITY    force an affinity, e.g. "mlp_control_sa=CPU_P#0"
  XPURT_CPSAT_WORKERS   CP-SAT workers (default 4)
  XPURT_PIN_DUMP        debug: write each affinity's CP-SAT payload to <prefix>.<k>.json
"""
from __future__ import annotations

import bisect
import itertools
import json
import math
import os
import re
import subprocess
import time

import numpy as np

from codegen_contract import PRICED_OUT_MS
from profile_loader import COMBO_PENALTY_CAP_MS, COMBO_PENALTY_MULT

LAST_RESULT: dict = {}

_NS = 1_000_000          # integer grid: nanoseconds per millisecond
_EPS = 1e-9


def _ceil_ns(v: float) -> int:
    return int(math.ceil(float(v) * _NS - _EPS))


def _floor_ns(v: float) -> int:
    return int(math.floor(float(v) * _NS + _EPS))


def _real_options(op) -> list[int]:
    """Combination indices whose duration is a real profile: not priced out by the codegen
    contract and not the unsupported-option penalty of profile_loader._penalise_unsupported."""
    pt = [float(x) for x in op.processing_times]
    ok = [c for c, d in enumerate(pt) if d < PRICED_OUT_MS * 0.999]
    if len(ok) > 1:
        best = min(pt[c] for c in ok)
        pen = best + min(COMBO_PENALTY_CAP_MS, COMBO_PENALTY_MULT * (best or 1.0))
        real = [c for c in ok if abs(pt[c] - pen) > 1e-9 or pt[c] == best]
        if real:
            ok = real
    return ok


class _Busy:
    """Per-machine sorted, non-overlapping [s, e) blocks in integer ns."""

    def __init__(self, n_mach: int):
        self.s = [[] for _ in range(n_mach)]
        self.e = [[] for _ in range(n_mach)]

    def add(self, m: int, a: int, b: int):
        if b <= a:
            return        # zero-length: occupies nothing (and would break the tie order)
        k = bisect.bisect_left(self.s[m], a)
        self.s[m].insert(k, a)
        self.e[m].insert(k, b)

    def earliest(self, machines, ready: int, d: int) -> int:
        t = ready
        while True:
            moved = False
            for m in machines:
                k = bisect.bisect_left(self.s[m], t + d) - 1
                if k >= 0 and self.e[m][k] > t:
                    t = self.e[m][k]
                    moved = True
            if not moved:
                return t

    def merged(self, m: int) -> list[list[int]]:
        out = []
        for a, b in zip(self.s[m], self.e[m]):
            if out and a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out


def _network_of(job_name: str, periodic_nets: list[str]) -> str | None:
    for net in periodic_nets:
        rest = job_name[len(net):]
        if job_name.startswith(net) and rest.isdigit():
            return net
    return None


def _cpsat_python() -> str | None:
    try:
        import ortools  # noqa: F401
        return ""        # in-process
    except ImportError:
        from cpsat_scheduler import cpsat_available
        return cpsat_available()


def _solve_payload(payload: dict) -> dict:
    py = _cpsat_python()
    if py is None:
        raise RuntimeError("periodic_pin: no ortools interpreter (set XPURT_CPSAT_PYTHON)")
    if py == "":
        import _periodic_pin_cpsat
        return _periodic_pin_cpsat.solve(payload)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_periodic_pin_cpsat.py")
    r = subprocess.run([py, script], input=json.dumps(payload), capture_output=True,
                       text=True, check=True)
    return json.loads(r.stdout)


def periodic_pin_schedule(workload, time_limit: float = 60.0,
                          restrict_to_nonperiodic: bool = True,
                          workers: int | None = None, verbose: bool = True,
                          ) -> tuple[np.ndarray, np.ndarray]:
    T0 = time.time()
    ops = workload.operations
    n = len(ops)
    combos = workload.get_machine_combinations()
    mach = list(workload.machines)
    midx = {m: k for k, m in enumerate(mach)}
    combo_m = [[midx[m] for m in c] for c in combos]
    n_combo = len(combos)
    tr = np.asarray(workload.get_transfer_times(), dtype=float)
    ctr = [[_ceil_ns(tr[combo_m[a][0]][combo_m[b][0]]) if combo_m[a][0] != combo_m[b][0] else 0
            for b in range(n_combo)] for a in range(n_combo)]
    pos = {id(o): k for k, o in enumerate(ops)}
    preds = [[pos[id(p)] for p in o.predecessors] for o in ops]
    workers = workers or int(os.environ.get("XPURT_CPSAT_WORKERS", "4") or 4)
    mode = os.environ.get("XPURT_PIN_APERIODIC", "cpsat")
    tl2 = float(os.environ.get("XPURT_PIN_PHASE2_S", "30") or 0)

    periodic = [i for i, o in enumerate(ops) if o.min_start_t is not None or o.max_end_t is not None]
    pset = set(periodic)
    aper = [i for i in range(n) if i not in pset]
    nets_by_name = {}
    jn = workload.job_names
    # periodic network names: job names "<net><k>" -> net (strip the instance number)
    pnames = sorted({re.sub(r"\d+$", "", jn[ops[i].job_id]) for i in periodic}, key=len, reverse=True)
    inst = {}            # job_id -> op indices (topological: preds before succs)
    for i in periodic:
        net = _network_of(jn[ops[i].job_id], pnames)
        if net is None:
            raise RuntimeError(f"periodic_pin: cannot tell the network of {jn[ops[i].job_id]}")
        nets_by_name.setdefault(net, set()).add(ops[i].job_id)
        inst.setdefault(ops[i].job_id, []).append(i)
    for j, lst in inst.items():
        inst[j] = _topo(lst, preds)

    # 1. pin candidates: singleton combos with a real profile for every dispatch of the net
    cand = {}
    for net, jobs in nets_by_name.items():
        ok = None
        for j in jobs:
            for i in inst[j]:
                r = {c for c in _real_options(ops[i]) if len(combos[c]) == 1}
                ok = r if ok is None else ok & r
        cand[net] = sorted(ok or [])
        if not cand[net]:
            raise RuntimeError(f"periodic_pin: no single core runs every dispatch of {net}")
    forced = os.environ.get("XPURT_PIN_AFFINITY", "")
    for kv in filter(None, (x.strip() for x in forced.split(","))):
        net, m = kv.split("=")
        cand[net] = [c for c in cand[net] if combos[c] == [m]]
    nets = sorted(cand)
    affinities = list(itertools.product(*(cand[nt] for nt in nets)))

    # aperiodic options
    aopts = {i: _real_options(ops[i]) for i in aper}
    dur_ns = {i: {c: _ceil_ns(ops[i].processing_times[c]) for c in aopts[i]} for i in aper}
    aloc = {i: k for k, i in enumerate(aper)}

    def lower_bound(busy):
        # critical path with each op's fastest option that is not blocked forever
        lb = {}
        for i in _topo(aper, preds):
            r = max([lb[j] for j in preds[i] if j in lb] + [0])
            lb[i] = r + min(dur_ns[i].values())
        return max(lb.values()) if lb else 0

    results = []
    best = None
    for aff in affinities:
        pin = dict(zip(nets, aff))
        tag = ", ".join(f"{nt}->{combos[c][0]}" for nt, c in pin.items())
        t = np.zeros(n)
        cidx = np.zeros(n, dtype=int)
        busy = _Busy(len(mach))
        misses = 0
        # 2. pinned periodic placement, instances in release order
        order = sorted(inst, key=lambda j: (float(ops[inst[j][0]].min_start_t or 0.0), j))
        end_f = {}
        for j in order:
            net = _network_of(jn[j], pnames)
            c = pin[net]
            for i in inst[j]:
                o = ops[i]
                ready = max([_ceil_ns(o.min_start_t or 0.0)]
                            + [end_f[p] + ctr[cidx[p]][c] for p in preds[i] if p in end_f])
                d = _ceil_ns(o.processing_times[c])
                a = busy.earliest(combo_m[c], ready, d)
                t[i] = a / _NS
                cidx[i] = c
                end_f[i] = a + d          # integer ns
                for m in combo_m[c]:
                    busy.add(m, a, a + d)
            last = inst[j][-1]
            if ops[last].max_end_t is not None and end_f[last] / _NS > float(ops[last].max_end_t) + 1e-6:
                misses += 1
        fixed = [busy.merged(m) for m in range(len(mach))]
        periodic_end = max(end_f.values()) / _NS if end_f else 0.0
        lb = lower_bound(busy)
        rec = {"affinity": {nt: combos[c][0] for nt, c in pin.items()}, "periodic_misses": misses,
               "aperiodic_lb_ms": lb / _NS}
        if best is not None and (misses, lb) >= (best["periodic_misses"], best["aperiodic_ms"] * _NS):
            rec["skipped"] = "lower bound cannot beat the incumbent"
            results.append(rec)
            if verbose:
                print(f"  periodic_pin [{tag}]: misses={misses} LB={lb / _NS:.3f} ms -> skipped")
            continue
        # 3a. insertion-based HEFT on the residual capacity (hint / fallback)
        t_h = time.time()
        mean = {i: np.mean(list(dur_ns[i].values())) for i in aper}
        rank = {}
        succ = {i: [] for i in aper}
        for i in aper:
            for p in preds[i]:
                if p in succ:
                    succ[p].append(i)
        for i in reversed(_topo(aper, preds)):
            rank[i] = mean[i] + max([rank[s] for s in succ[i]] + [0])
        hs, hc, he = {}, {}, {}
        done = set()
        ready_list = [i for i in aper if not any(p in aloc for p in preds[i])]
        while ready_list:
            ready_list.sort(key=lambda i: -rank[i])
            i = ready_list.pop(0)
            bestf = None
            for c in aopts[i]:
                r = max([he[p] + ctr[hc[p]][c] for p in preds[i] if p in he] + [0])
                s0 = busy.earliest(combo_m[c], r, dur_ns[i][c])
                f = s0 + dur_ns[i][c]
                if bestf is None or f < bestf[0]:
                    bestf = (f, s0, c)
            f, s0, c = bestf
            hs[i], hc[i], he[i] = s0, c, f
            for m in combo_m[c]:
                busy.add(m, s0, f)
            done.add(i)
            for s_ in succ[i]:
                if all(p in done or p not in aloc for p in preds[s_]):
                    ready_list.append(s_)
        hint_mk = max(he.values()) if he else 0
        rec.update(hint_ms=hint_mk / _NS, hint_wall_s=time.time() - t_h)
        starts, chosen = hs, hc
        mk = hint_mk
        if mode == "cpsat" and aper:
            payload = {
                "opts": [[[c, dur_ns[i][c]] for c in aopts[i]] for i in aper],
                "preds": [[aloc[p] for p in preds[i] if p in aloc] for i in aper],
                "combo_machines": combo_m, "transfer": ctr, "fixed": fixed,
                "ub": int(hint_mk), "hint": {"start": [hs[i] for i in aper], "combo": [hc[i] for i in aper]},
                "time_limit": time_limit, "phase2_time_limit": tl2, "workers": workers, "seed": 0,
            }
            rec["fixed_intervals_in_model"] = sum(1 for fm in fixed for a, _ in fm if a < hint_mk)
            if os.environ.get("XPURT_PIN_DUMP"):
                with open(os.environ["XPURT_PIN_DUMP"] + f".{len(results)}.json", "w") as f:
                    json.dump(payload, f)
            r = _solve_payload(payload)
            rec["cpsat"] = {k: v for k, v in r.items() if k not in ("start", "combo")}
            if r.get("ok"):
                starts = {i: r["start"][aloc[i]] for i in aper}
                chosen = {i: r["combo"][aloc[i]] for i in aper}
                mk = r["makespan"]
        for i in aper:
            t[i] = starts[i] / _NS
            cidx[i] = chosen[i]
        all_end = max(periodic_end, mk / _NS)
        split = {}
        for i in aper:
            lab = "+".join(combos[chosen[i]])
            split[lab] = split.get(lab, 0) + 1
        rec.update(aperiodic_ms=mk / _NS, all_ops_end_ms=all_end, aperiodic_split=split,
                   handoff_edges=sum(1 for i in aper for p in preds[i]
                                     if p in aloc and chosen[p] != chosen[i]))
        results.append(rec)
        if verbose:
            cp = rec.get("cpsat", {})
            print(f"  periodic_pin [{tag}]: misses={misses} LB={lb / _NS:.3f} hint={hint_mk / _NS:.3f} "
                  f"cpsat={cp.get('phase1_status')}/{cp.get('phase2_status')} "
                  f"aperiodic={mk / _NS:.3f} ms split={split} vars={cp.get('n_vars')}", flush=True)
        key = (misses, mk, all_end)
        if best is None or key < best["key"]:
            best = {"key": key, "periodic_misses": misses, "aperiodic_ms": mk / _NS,
                    "t": t.copy(), "c": cidx.copy(), "rec": rec}
    alpha = np.zeros((n, n_combo))
    alpha[np.arange(n), best["c"]] = 1.0
    LAST_RESULT.clear()
    LAST_RESULT.update(chosen=best["rec"], affinities=results, wall_s=time.time() - T0,
                       aperiodic_ops=len(aper), periodic_ops=len(periodic), mode=mode,
                       time_limit_s=time_limit, phase2_time_limit_s=tl2, workers=workers)
    if verbose:
        print(f"  periodic_pin: chose {best['rec']['affinity']} aperiodic={best['aperiodic_ms']:.3f} ms "
              f"misses={best['periodic_misses']} wall={LAST_RESULT['wall_s']:.1f}s", flush=True)
    return best["t"], alpha


def _topo(idx: list[int], preds: list[list[int]]) -> list[int]:
    s = set(idx)
    indeg = {i: sum(1 for p in preds[i] if p in s) for i in idx}
    succ = {i: [] for i in idx}
    for i in idx:
        for p in preds[i]:
            if p in s:
                succ[p].append(i)
    out, q = [], [i for i in idx if indeg[i] == 0]
    q.sort()
    while q:
        i = q.pop(0)
        out.append(i)
        for j in succ[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                q.append(j)
    if len(out) != len(idx):
        raise RuntimeError("periodic_pin: dependency cycle")
    return out
