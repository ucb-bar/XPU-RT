"""CP-SAT model for the aperiodic part of a periodic-pin schedule (see periodic_pin.py).

Takes a plain-JSON payload so it can run in-process (when ortools imports) or out of
process under XPURT_CPSAT_PYTHON, like _cpsat_solve.py:

    python _periodic_pin_cpsat.py < payload.json > result.json

Payload (all times integer nanoseconds):
  opts[i]         list of [combo, duration] options of aperiodic op i
  preds[i]        local indices of op i's predecessors
  combo_machines  machine indices of each combination
  transfer[c][d]  hand-off time from an op on combo c to a successor on combo d
  fixed[m]        [start, end) blocks machine m is busy with pinned periodic work
  ub              upper bound on every end (the hint's makespan)
  hint            {"start": [...], "combo": [...], "flex": [...]} (optional)
  flex            switch mode: [release, [[combo, block], ...]] per periodic instance whose core is a
                  decision (the instance runs back to back from its release on the chosen core)
  time_limit, phase2_time_limit, workers, seed

Phase 1 minimises the aperiodic makespan. Phase 2 (if phase2_time_limit > 0) keeps the
phase-1 makespan as a bound and minimises the number of precedence edges whose two ends
run on different combinations (hand-offs the plan does not charge but the device pays).
"""
from __future__ import annotations

import json
import sys
import time


def solve(p: dict) -> dict:
    from ortools.sat.python import cp_model

    n = len(p["opts"])
    ub = int(p["ub"])
    combo_machines = p["combo_machines"]
    n_mach = len(p["fixed"])
    transfer = p["transfer"]

    def build(hint):
        m = cp_model.CpModel()
        s, e, lits = [], [], []
        per_mach = [[] for _ in range(n_mach)]
        for i, opts in enumerate(p["opts"]):
            dmin = min(d for _, d in opts)
            si = m.NewIntVar(0, ub - dmin, f"s{i}")
            ei = m.NewIntVar(dmin, ub, f"e{i}")
            li = {}
            if len(opts) == 1:
                c, d = opts[0]
                m.Add(ei == si + d)
                iv = m.NewIntervalVar(si, d, ei, f"I{i}")
                li[c] = None
                for mm in combo_machines[c]:
                    per_mach[mm].append(iv)
            else:
                for c, d in opts:
                    b = m.NewBoolVar(f"x{i}_{c}")
                    iv = m.NewOptionalIntervalVar(si, d, ei, b, f"I{i}_{c}")
                    li[c] = b
                    for mm in combo_machines[c]:
                        per_mach[mm].append(iv)
                m.AddExactlyOne(li.values())
            s.append(si); e.append(ei); lits.append(li)
        # switch mode: periodic instances whose core is a decision (fixed start = release)
        flits = []
        for k, (r, fopts) in enumerate(p.get("flex", [])):
            fl = {}
            if len(fopts) == 1:
                c, d = fopts[0]
                iv = m.NewIntervalVar(r, d, r + d, f"P{k}")
                fl[c] = None
                for mm in combo_machines[c]:
                    per_mach[mm].append(iv)
            else:
                for c, d in fopts:
                    b = m.NewBoolVar(f"y{k}_{c}")
                    iv = m.NewOptionalIntervalVar(r, d, r + d, b, f"P{k}_{c}")
                    fl[c] = b
                    for mm in combo_machines[c]:
                        per_mach[mm].append(iv)
                m.AddExactlyOne(fl.values())
            flits.append(fl)
        for mm in range(n_mach):
            fx = [m.NewIntervalVar(a, b - a, b, f"F{mm}_{k}")
                  for k, (a, b) in enumerate(p["fixed"][mm]) if a < ub]
            if per_mach[mm]:
                m.AddNoOverlap(per_mach[mm] + fx)

        def lit(i, c):
            v = lits[i][c]
            return v  # None means the option is the op's only one (always true)

        for i, ps in enumerate(p["preds"]):
            for j in ps:
                m.Add(s[i] >= e[j])
                for cj, _ in p["opts"][j]:
                    for ci, _ in p["opts"][i]:
                        tt = int(transfer[cj][ci])
                        if tt <= 0:
                            continue
                        enf = [x for x in (lit(j, cj), lit(i, ci)) if x is not None]
                        m.Add(s[i] >= e[j] + tt).OnlyEnforceIf(enf)
        mk = m.NewIntVar(0, ub, "makespan")
        m.AddMaxEquality(mk, e)
        if hint:
            for i in range(n):
                m.AddHint(s[i], int(hint["start"][i]))
                for c, b in lits[i].items():
                    if b is not None:
                        m.AddHint(b, 1 if c == hint["combo"][i] else 0)
            for k, fl in enumerate(flits):
                for c, b in fl.items():
                    if b is not None:
                        m.AddHint(b, 1 if c == hint["flex"][k] else 0)
        m._flits = flits
        return m, s, e, lits, mk

    def run(m, tl):
        sol = cp_model.CpSolver()
        sol.parameters.max_time_in_seconds = float(tl)
        sol.parameters.num_search_workers = int(p.get("workers", 4))
        sol.parameters.random_seed = int(p.get("seed", 0))
        t0 = time.time()
        st = sol.Solve(m)
        return sol, st, time.time() - t0

    def read_flex(sol, flits):
        return [next(iter(fl)) if len(fl) == 1 else next(c for c, b in fl.items() if sol.Value(b))
                for fl in flits]

    def read(sol, s, lits):
        start = [int(sol.Value(x)) for x in s]
        combo = []
        for li in lits:
            if len(li) == 1:
                combo.append(next(iter(li)))
            else:
                combo.append(next(c for c, b in li.items() if sol.Value(b)))
        return start, combo

    m, s, e, lits, mk = build(p.get("hint"))
    m.Minimize(mk)
    proto = m.Proto()
    n_vars = len(proto.variables)
    n_bools = sum(1 for li in lits for b in li.values() if b is not None)
    n_flex_bools = sum(1 for fl in m._flits for b in fl.values() if b is not None)
    sol, st, wall1 = run(m, p["time_limit"])
    out = {"phase1_status": sol.StatusName(st), "phase1_wall_s": wall1,
           "n_vars": n_vars, "n_presence_bools": n_bools, "n_flex_bools": n_flex_bools, "n_constraints": len(proto.constraints)}
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        out["ok"] = False
        return out
    best_mk = int(sol.Value(mk))
    out.update(ok=True, makespan=best_mk, bound=int(sol.BestObjectiveBound()))
    out["start"], out["combo"] = read(sol, s, lits)
    out["flex"] = read_flex(sol, m._flits)
    tl2 = float(p.get("phase2_time_limit", 0) or 0)
    edges = [(j, i) for i, ps in enumerate(p["preds"]) for j in ps]
    if tl2 > 0 and edges and any(len(o) > 1 for o in p["opts"]):
        m2, s2, e2, lits2, mk2 = build({"start": out["start"], "combo": out["combo"], "flex": out["flex"]})
        m2.Add(mk2 <= best_mk)
        cross = []
        for (j, i) in edges:
            common = set(lits2[j]) & set(lits2[i])
            same = []
            for c in common:
                a, b = lits2[j][c], lits2[i][c]
                if a is None and b is None:
                    same = None
                    break
                y = m2.NewBoolVar("")
                for x in (a, b):
                    if x is not None:
                        m2.AddImplication(y, x)
                same.append(y)
            if same is None:
                continue  # both ends forced onto the same combo
            z = m2.NewBoolVar("")
            m2.Add(sum(same) + z >= 1)
            cross.append(z)
        m2.Minimize(sum(cross))
        sol2, st2, wall2 = run(m2, tl2)
        out.update(phase2_status=sol2.StatusName(st2), phase2_wall_s=wall2)
        if st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            out["start"], out["combo"] = read(sol2, s2, lits2)
            out["flex"] = read_flex(sol2, m2._flits)
            out["handoff_edges"] = int(sol2.ObjectiveValue())
            out["makespan"] = max(out["start"][i] + dict(map(tuple, p["opts"][i]))[out["combo"][i]]
                                  for i in range(n))
    return out


if __name__ == "__main__":
    print(json.dumps(solve(json.load(sys.stdin))))
