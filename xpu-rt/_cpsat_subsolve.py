"""Structure-fixed CP-SAT subsolve (agent solver). Runs under an interpreter with ortools; talks JSON.

The payload is cpsat_scheduler.build_payload's (integer microseconds, same durations, transfers, machines, windows)
plus, per operation, `allowed`: the combinations the structure proposal leaves open (usually exactly one) and an
optional extra window [lo, hi]. With the combinations fixed the model is timing only: one interval per (op, allowed
combination) on every machine of the combination, NoOverlap per machine, precedence + transfer, release.

Non-periodic ops add the makespan (cmax; restrict_to_nonperiodic as in _cpsat_solve.py) as a strictly secondary
objective.
Deadlines are soft so an infeasible structure still yields a schedule and a measure of how far off it is: each job's
last operation gets late_j >= end - deadline (>= 0); the objective is the summed lateness. Operations may run past the
hyperperiod up to `horizon_factor` x H (reported as lateness). With open choices the per-machine cap (cap x H) is a hard
row over the combination literals, as in _cpsat_solve.py (K1-A5); with every combination fixed it is a constant and is
only reported by the caller.
"""
import json
import sys
import time

from ortools.sat.python import cp_model


def main(inp, outp):
    m = json.load(open(inp))
    n = m["n"]
    dur, pred, transfer = m["dur"], m["pred"], m["transfer"]
    first_machine, combo_machines = m["first_machine"], m["combo_machines"]
    min_start, max_end = m["min_start"], m["max_end"]
    allowed, win = m["allowed"], m.get("window") or [None] * n
    last_of_job = m["job_last"]                 # op index of every job's last operation
    H = int(m["H"])
    horizon = int(H * float(m.get("horizon_factor", 1.5)))
    cap_us = m.get("cap_us")
    if cap_us is not None and not isinstance(cap_us, list):      # one cap for every machine (older payloads)
        cap_us = [cap_us] * len(transfer)

    model = cp_model.CpModel()
    start, end, lits = [], [], []
    per_machine = [[] for _ in range(len(transfer))]
    load_terms = [[] for _ in range(len(transfer))]
    for i in range(n):
        lo = int(min_start[i])
        hi = horizon
        if win[i]:
            if win[i][0] is not None:
                lo = max(lo, int(win[i][0]))
            if win[i][1] is not None:
                hi = min(hi, int(win[i][1]))
        s = model.NewIntVar(lo, horizon, f"s{i}")
        e = model.NewIntVar(0, horizon, f"e{i}")
        model.Add(e <= hi)
        A = allowed[i]
        row = {}
        if len(A) == 1:
            c = A[0]
            d = int(dur[i][c])
            model.Add(e == s + d)
            iv = model.NewIntervalVar(s, d, e, f"iv{i}")
            for mi in combo_machines[c]:
                per_machine[mi].append(iv)
            row[c] = None
        else:
            dv = model.NewIntVar(0, horizon, f"d{i}")
            model.Add(e == s + dv)
            bs = []
            for c in A:
                b = model.NewBoolVar(f"a{i}_{c}")
                model.Add(dv == int(dur[i][c])).OnlyEnforceIf(b)
                iv = model.NewOptionalIntervalVar(s, int(dur[i][c]), e, b, f"iv{i}_{c}")
                for mi in combo_machines[c]:
                    per_machine[mi].append(iv)
                    load_terms[mi].append((int(dur[i][c]), b))
                row[c] = b
                bs.append(b)
            model.AddExactlyOne(bs)
        start.append(s)
        end.append(e)
        lits.append(row)
    for ivs in per_machine:
        if len(ivs) > 1:
            model.AddNoOverlap(ivs)
    # cap rows only matter where something is still open
    if cap_us is not None:
        fixed_load = [0] * len(transfer)
        for i in range(n):
            if len(allowed[i]) == 1:
                for mi in combo_machines[allowed[i][0]]:
                    fixed_load[mi] += int(dur[i][allowed[i][0]])
        for mi, terms in enumerate(load_terms):
            if terms:
                model.Add(fixed_load[mi] + sum(d * b for d, b in terms) <= int(cap_us[mi]))
    for i in range(n):
        for p in pred[i]:
            for cp_, bp in lits[p].items():
                for c, bi in lits[i].items():
                    tt = transfer[first_machine[cp_]][first_machine[c]]
                    cond = [b for b in (bp, bi) if b is not None]
                    ct = model.Add(start[i] >= end[p] + tt)
                    if cond:
                        ct.OnlyEnforceIf(cond)
    late = []
    for j in last_of_job:
        if max_end[j] < 0:
            continue
        lv = model.NewIntVar(0, horizon, f"late{j}")
        model.Add(lv >= end[j] - int(max_end[j]))
        late.append((j, lv))
    # beyond the hyperperiod also counts (the table is cyclic; nothing may cross H)
    over = []
    if m.get("H_declared", True):
        for j in last_of_job:
            ov = model.NewIntVar(0, horizon, f"over{j}")
            model.Add(ov >= end[j] - H)
            over.append(ov)
    obj = sum(v for _, v in late) + sum(over)
    # Makespan as _cpsat_solve.py defines it (cmax over the non-periodic ops when restrict_to_nonperiodic, else over all
    # ops), as a strictly secondary term, on workloads with non-periodic ops only (mixed periodic + aperiodic, or a
    # makespan workload without a hyperperiod). On all-periodic workloads the subsolve keeps the pure lateness objective
    # (periodic ops are bound by their windows; tables there are unchanged by this).
    periodic = m.get("periodic") or [True] * n
    cmax = None
    if not all(periodic) and m.get("makespan_secondary", True):
        targets = [i for i in range(n) if not periodic[i]] if m.get("restrict_to_nonperiodic", True) else list(range(n))
        cmax = model.NewIntVar(0, horizon, "cmax")
        for i in targets:
            model.Add(cmax >= end[i])
        model.Minimize(obj * (horizon + 1) + cmax)
    else:
        model.Minimize(obj)
    if m.get("hint_start"):
        for i, v in enumerate(m["hint_start"]):
            if v is not None:
                model.AddHint(start[i], int(v))

    sv = cp_model.CpSolver()
    sv.parameters.max_time_in_seconds = float(m.get("time_limit", 30))
    sv.parameters.num_search_workers = int(m.get("workers", 4))
    sv.parameters.random_seed = int(m.get("random_seed", 0))
    if m.get("det_time"):
        # heur solver (opt-in): a deterministic-time limit (with one worker) makes the result independent of host load;
        # the wall limit above stays as a safety net only
        sv.parameters.max_deterministic_time = float(m["det_time"])
    if m.get("interleave"):
        # heur solver (opt-in): the multi-worker portfolio (LNS, core, ...) run deterministically on ONE thread:
        # `workers` subsolvers interleaved in fixed-size batches (CP-SAT interleave_search)
        sv.parameters.interleave_search = True
        if m.get("interleave_batch"):
            sv.parameters.interleave_batch_size = int(m["interleave_batch"])
    for k, v in (m.get("sat_params") or {}).items():
        # enum values by name (e.g. "PORTFOLIO_WITH_QUICK_RESTART_SEARCH")
        setattr(sv.parameters, k, getattr(type(sv.parameters), v) if isinstance(v, str) else v)
    t0 = time.time()
    st = sv.Solve(model)
    out = {"status": sv.StatusName(st), "wall": round(time.time() - t0, 3)}
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        out["objective"] = sv.ObjectiveValue()
        out["bound"] = sv.BestObjectiveBound()
        out["start"] = [sv.Value(x) for x in start]
        out["end"] = [sv.Value(x) for x in end]
        out["combo"] = [next(c for c, b in lits[i].items() if b is None or sv.Value(b)) for i in range(n)]
        out["late"] = {str(j): sv.Value(v) for j, v in late if sv.Value(v) > 0}
        if cmax is not None:
            out["cmax"] = sv.Value(cmax)
    json.dump(out, open(outp, "w"))
    print(f"subsolve status={out['status']} wall={out['wall']}s obj={out.get('objective')}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
