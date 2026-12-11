"""CP-SAT solve step. Runs under an interpreter that has ortools; talks JSON.

Kept deliberately dependency-free apart from ortools so it can run in a bare
venv: see cpsat_scheduler.py for why it is a separate process at all.
"""
import json
import os
import sys
import time

from ortools.sat.python import cp_model


def main(inp, outp):
    m = json.load(open(inp))
    n, n_combos = m["n"], m["n_combos"]
    dur, pred = m["dur"], m["pred"]
    conflict, first_machine, transfer = m["conflict"], m["first_machine"], m["transfer"]
    # Machines each combination occupies. Falls back to the first machine only
    # if an older payload omits it.
    combo_machines = m.get("combo_machines") or [[c] for c in first_machine]
    min_start, max_end, periodic = m["min_start"], m["max_end"], m["periodic"]

    horizon = sum(max(d for d in row if d >= 0) if any(d >= 0 for d in row) else 0
                  for row in dur)
    # A guard band (below) makes each op hold its machines longer than it runs;
    # the horizon has to cover that serialised, reserved time.
    guard = float(m.get("guard", 1.0))
    horizon = int(-(-horizon * max(1.0, guard) // 1))
    horizon = max(horizon, max((v for v in max_end if v >= 0), default=0)) + 1
    # XPURT_CPSAT_APER_HORIZON (computed in cpsat_scheduler.build_payload): a
    # bound every aperiodic end fits under in some feasible schedule, in place
    # of the sum of every op's largest duration. Periodic ops keep max_end.
    horizon_sum_of_max = horizon
    if m.get("aper_horizon") is not None:
        horizon = max(int(m["aper_horizon"]), max((v for v in max_end if v >= 0), default=0)) + 1
        print(f"cpsat horizon: aper_horizon bound {horizon - 1} (sum-of-max was {horizon_sum_of_max - 1}); "
              f"guards={json.dumps(m.get('guards', {}))}")

    # ------------------------------------------------------------------
    # Redundant bounds.
    #
    # The formulation below is *implied* by the model already: it adds no
    # solutions and removes none. It exists because AddNoOverlap and the
    # reified precedence/duration constraints are invisible to the linear
    # relaxation CP-SAT prunes against, so the reported objective bound stayed
    # near the critical path of a single operation while the incumbent sat 17x
    # higher (5.07 ms against 85.42 on control_mix_gempair). Everything here is
    # a linear statement in the combination literals, which the relaxation can
    # actually use.
    #
    # XPURT_CPSAT_BOUNDS selects which to apply -- "0"/"none" for the original
    # model, or a comma list of prec,dur,tail,load -- so each can be measured
    # on its own.
    _b = os.environ.get("XPURT_CPSAT_BOUNDS")
    if _b is None:
        BOUNDS = {"prec", "dur", "tail", "load"}
    elif _b.strip().lower() in ("0", "none", ""):
        BOUNDS = set()
    else:
        BOUNDS = {x.strip() for x in _b.split(",") if x.strip()}

    succ = [[] for _ in range(n)]
    for i in range(n):
        for p in pred[i]:
            succ[p].append(i)
    indeg = [len(pred[i]) for i in range(n)]
    stack = [i for i in range(n) if indeg[i] == 0]
    topo = []
    while stack:
        u = stack.pop()
        topo.append(u)
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    # A cycle would make the head/tail recurrences meaningless, and a wrong
    # lower bound is far worse than a weak one: drop the path bounds instead.
    acyclic = len(topo) == n
    if not acyclic:
        BOUNDS -= {"tail"}

    usable_c = [[c for c in range(n_combos) if dur[i][c] >= 0] for i in range(n)]
    min_dur = [min((dur[i][c] for c in usable_c[i]), default=0) for i in range(n)]

    # Cheapest transfer over any pair of combinations the two ops could take:
    # a valid lower bound on the edge's real cost, whatever gets assigned.
    tt_edge = {}
    for i in range(n):
        for p in pred[i]:
            if usable_c[p] and usable_c[i]:
                tt_edge[(p, i)] = min(
                    transfer[first_machine[cp]][first_machine[c]]
                    for cp in usable_c[p] for c in usable_c[i])
            else:
                tt_edge[(p, i)] = 0

    targets = ([i for i in range(n) if not periodic[i]]
               if m["restrict_to_nonperiodic"] else list(range(n)))
    if not targets:
        targets = list(range(n))
    is_target = [False] * n
    for i in targets:
        is_target[i] = True

    # head[i]: earliest instant op i can start, from min_start and the longest
    # chain of minimum durations reaching it.
    head = list(min_start)
    if acyclic:
        for u in topo:
            h = min_start[u]
            for p in pred[u]:
                h = max(h, head[p] + min_dur[p] + tt_edge[(p, u)])
            head[u] = h

    # tail[i]: minimum work that must still follow op i before every target
    # downstream of it has finished. None means "no target is reachable", in
    # which case cmax says nothing about this op and it gets no constraint.
    tail = [None] * n
    if acyclic:
        for u in reversed(topo):
            best = 0 if is_target[u] else None
            for v in succ[u]:
                if tail[v] is None:
                    continue
                cand = tt_edge[(u, v)] + min_dur[v] + tail[v]
                if best is None or cand > best:
                    best = cand
            tail[u] = best

    # Static critical-path bound, also the yardstick for deciding which
    # periodic operations are certain to land inside [0, cmax].
    lb_cp = 0
    for i in range(n):
        if tail[i] is not None:
            lb_cp = max(lb_cp, head[i] + min_dur[i] + tail[i])

    model = cp_model.CpModel()
    start, end, combo_lit, dur_var = [], [], [], []
    phase_group = m.get("phase_group")
    phase_var = []
    if phase_group:
        grid, pmax = int(m["phase_grid"]), int(m["phase_max"])
        for g, nn in enumerate(m["phase_names"]):
            k = model.NewIntVar(0, pmax // grid, f"phk{g}")
            pv = model.NewIntVar(0, pmax, f"ph{g}")
            model.Add(pv == grid * k)
            phase_var.append(pv)
    for i in range(n):
        # head[i] >= min_start[i] by construction; it folds in the precedence
        # chain so the domain starts where the operation actually could.
        lo = min(head[i], horizon) if "prec" in BOUNDS else min_start[i]
        hi = max_end[i] if max_end[i] >= 0 else horizon
        s = model.NewIntVar(lo, horizon, f"s{i}")
        e = model.NewIntVar(0, horizon, f"e{i}")
        d = model.NewIntVar(0, horizon, f"d{i}")
        # A boolean per (op, usable combination): exactly one is true, and it
        # selects that combination's duration.
        lits = []
        for c in range(n_combos):
            if dur[i][c] < 0:
                lits.append(None)
                continue
            b = model.NewBoolVar(f"a{i}_{c}")
            lits.append(b)
            model.Add(d == dur[i][c]).OnlyEnforceIf(b)
        usable = [b for b in lits if b is not None]
        if not usable:                      # unusable everywhere: pin to zero
            b = model.NewBoolVar(f"a{i}_0")
            lits[0] = b
            model.Add(b == 1)
            model.Add(d == 0)
            usable = [b]
        model.AddExactlyOne(usable)
        # The reified `d == dur[i][c] if b` above is exact but opaque to the
        # relaxation. Exactly one literal is true, so the duration is equally
        # a plain linear function of them -- and that form the relaxation can
        # propagate, which is what makes the machine-load bound below bite.
        if "dur" in BOUNDS:
            terms = [dur[i][c] * lits[c] for c in range(n_combos)
                     if lits[c] is not None and dur[i][c] >= 0]
            if terms:
                model.Add(d == sum(terms))
        model.Add(e == s + d)
        pgi = phase_group[i] if phase_group else -1
        if pgi >= 0:                    # k1-gran release phase: window shifted by the network's phase
            model.Add(s >= min_start[i] + phase_var[pgi])
            if max_end[i] >= 0:
                model.Add(e <= hi + phase_var[pgi])
                if m.get("phase_hmax", -1) >= 0:
                    model.Add(e <= m["phase_hmax"])
        elif max_end[i] >= 0:
            model.Add(e <= hi)
        start.append(s); end.append(e); dur_var.append(d); combo_lit.append(lits)

    # No-overlap per machine: one optional interval per (op, combination),
    # present exactly when that combination is chosen. This is the piece the
    # MILP has to spell out as O(N^2) big-M ordering rows.
    n_machines = len(transfer)
    per_machine = [[] for _ in range(n_machines)]
    ivs = {}
    op_iv = {}   # (op, combination) -> its optional interval (read only by the opt-in start-slack rows below)
    for i in range(n):
        for c in range(n_combos):
            b = combo_lit[i][c]
            if b is None:
                continue
            if guard > 1.0 and dur[i][c] > 0:
                # Guard band: on its machines the op holds guard x its
                # duration, so whatever follows it on a core starts late only
                # if this op overruns by more than (guard - 1) x its length.
                # Precedence and the deadline still use the real duration.
                iv = model.NewOptionalFixedSizeIntervalVar(
                    start[i], int(-(-dur[i][c] * guard // 1)), b, f"iv{i}_{c}")
            else:
                iv = model.NewOptionalIntervalVar(start[i], dur_var[i], end[i], b,
                                                  f"iv{i}_{c}")
            op_iv[(i, c)] = iv
            # One interval per machine the combination actually occupies.
            #
            # This used to walk the conflict row and file the interval under
            # the FIRST conflicting combination's first machine, then break.
            # With sibling-core combinations -- ['CPU_P#0'], ['CPU_P#0',
            # 'CPU_P#1'], ['CPU_P#1'] -- combination 2 conflicts first with
            # combination 1, whose first machine is CPU_P#0, so ALL THREE
            # combinations landed on machine 0's list and machine 1's list
            # stayed empty. The single resulting AddNoOverlap then forbade
            # ['CPU_P#0'] and ['CPU_P#1'] from running at the same time, which
            # is precisely the two-hart parallelism the pair configurations
            # exist to use: CP-SAT was solving a model where a gemmini or rvv
            # pair is serialised. It answered that model correctly (85.42 ms on
            # control_mix_gempair against heft_edf's 60.07) and rejected a
            # correct schedule handed to it as a hint, reporting it "complete,
            # but infeasible".
            ivs[(i, c)] = iv
            for mi in combo_machines[c]:
                per_machine[mi].append(iv)
    for machine_intervals in per_machine:
        if len(machine_intervals) > 1:
            model.AddNoOverlap(machine_intervals)

    # hw-suite H26 (b), opt-in (payload key "start_slack", set by XPURT_START_SLACK_MARGINS; absent = unchanged model):
    # for a guarded op i with margin m and every machine its combination occupies, a guard interval [s_i - m, s_i) that no
    # op of the predecessor set may overlap on that machine. With the machine's no-overlap above this is exactly: every
    # predecessor-set op on the machine ends <= s_i - m or starts >= e_i. Guards may overlap each other and any op outside
    # the predecessor set (other periodic instances): one cumulative per machine, guards demand 1, predecessor ops demand
    # K = #guards on the machine, capacity K.
    ss = m.get("start_slack")
    if ss:
        g_m = [[] for _ in range(n_machines)]
        p_m = [[] for _ in range(n_machines)]
        for i, mm in ss["guard"]:
            mm = int(mm)
            for c in range(n_combos):
                b = combo_lit[i][c]
                if b is None or mm <= 0:
                    continue
                g = model.NewOptionalIntervalVar(start[i] - mm, mm, start[i], b, f"g{i}_{c}")
                for mi in combo_machines[c]:
                    g_m[mi].append(g)
        for j in ss["pred_ops"]:
            for c in range(n_combos):
                if (j, c) in op_iv:
                    for mi in combo_machines[c]:
                        p_m[mi].append(op_iv[(j, c)])
        n_rows = 0
        for mi in range(n_machines):
            if g_m[mi] and p_m[mi]:
                K = len(g_m[mi])
                model.AddCumulative(p_m[mi] + g_m[mi], [K] * len(p_m[mi]) + [1] * len(g_m[mi]), K)
                n_rows += 1
        print(f"cpsat start_slack: {len(ss['guard'])} guarded ops, {len(ss['pred_ops'])} predecessor-set ops, "
              f"{sum(map(len, g_m))} guard intervals, {n_rows} machine cumulatives")

    # Precedence, including the transfer cost between the predecessor's
    # combination and this op's.
    #
    # XPURT_CPSAT_LEAN_PREC=1 (opt-in, sched_regression 2026-12-04): the same
    # feasible set with far fewer rows. The transfer charged on an edge depends
    # only on the two combinations' first machines, and machines with identical
    # transfer rows and columns are interchangeable for it. So each op gets one
    # boolean per such machine class (the sum of its combination literals of
    # that class), the edge gets one unconditional row with the cheapest
    # transfer, and one reified row only for each (class, class) pair whose
    # transfer is dearer than that. The default encoding states n_combos^2
    # reified rows per edge (900 on a 30-combination K3 payload).
    lean = os.environ.get("XPURT_CPSAT_LEAN_PREC", "0") not in ("0", "", "off")
    if lean:
        cls_of_m, reps = [], []
        for a_ in range(n_machines):
            sig = (tuple(transfer[a_]), tuple(transfer[x][a_] for x in range(n_machines)))
            for k_, r_ in enumerate(reps):
                if r_ == sig:
                    cls_of_m.append(k_)
                    break
            else:
                reps.append(sig)
                cls_of_m.append(len(reps) - 1)
        n_cls = len(reps)
        rep_m = [cls_of_m.index(k_) for k_ in range(n_cls)]
        combo_cls = [cls_of_m[first_machine[c]] for c in range(n_combos)]
        cls_lit = []
        for i in range(n):
            row = []
            for k_ in range(n_cls):
                members = [combo_lit[i][c] for c in range(n_combos)
                           if combo_lit[i][c] is not None and combo_cls[c] == k_]
                if not members:
                    row.append(None)
                elif len(members) == sum(1 for b in combo_lit[i] if b is not None):
                    row.append(True)        # every usable combination is in this class
                elif len(members) == 1:
                    row.append(members[0])
                else:
                    kb = model.NewBoolVar(f"k{i}_{k_}")
                    model.Add(kb == sum(members))
                    row.append(kb)
            cls_lit.append(row)
        for i in range(n):
            for p in pred[i]:
                pairs = [(ki, kp) for ki in range(n_cls) if cls_lit[i][ki] is not None
                         for kp in range(n_cls) if cls_lit[p][kp] is not None]
                if not pairs:
                    continue
                tts = {(ki, kp): transfer[rep_m[kp]][rep_m[ki]] for ki, kp in pairs}
                lo_tt = min(tts.values())
                model.Add(start[i] >= end[p] + lo_tt)
                for (ki, kp), tt in tts.items():
                    if tt > lo_tt:
                        enf = [x for x in (cls_lit[i][ki], cls_lit[p][kp]) if x is not True]
                        if enf:
                            model.Add(start[i] >= end[p] + tt).OnlyEnforceIf(enf)
                        else:
                            model.Add(start[i] >= end[p] + tt)
    for i in (range(0) if lean else range(n)):
        for p in pred[i]:
            # The per-(combination, combination) rows below are all guarded by
            # OnlyEnforceIf, so until every pair is decided the relaxation sees
            # no precedence at all. Charging the cheapest transfer any pair
            # could incur is valid whatever gets chosen, and states the edge
            # unconditionally.
            if "prec" in BOUNDS:
                model.Add(start[i] >= end[p] + tt_edge[(p, i)])
            for c in range(n_combos):
                bi = combo_lit[i][c]
                if bi is None:
                    continue
                for cp_ in range(n_combos):
                    bp = combo_lit[p][cp_]
                    if bp is None:
                        continue
                    tt = transfer[first_machine[cp_]][first_machine[c]]
                    model.Add(start[i] >= end[p] + tt).OnlyEnforceIf([bi, bp])

    # power-pareto: profiled power constraints (cpsat_scheduler.build_payload, XPURT_POWER_CONSTRAINTS)
    pw = m.get("power")
    if pw:
        if pw.get("peak_cap_mW") is not None:
            cv, cd = [], []
            for (i, c), iv in ivs.items():
                if pw["demand_mW"][i][c] > 0:
                    cv.append(iv); cd.append(int(pw["demand_mW"][i][c]))
            if cv:
                model.AddCumulative(cv, cd, int(pw["peak_cap_mW"]))
        if pw.get("energy_cap_uJ") is not None:
            terms = [pw["energy_uJ"][i][c] * combo_lit[i][c] for i in range(n) for c in range(n_combos)
                     if combo_lit[i][c] is not None and pw["energy_uJ"][i][c]]
            if terms:
                model.Add(sum(terms) <= int(pw["energy_cap_uJ"]))

    # xm_test (DIAGNOSTIC, opt-in; unset = unchanged): co-run-aware constraint XPURT_CPSAT_CORUN=
    # "cap=N[,minw=4][,mindur=ms][,scope=all|class]": at most N wide (>= minw cores) op groups whose duration on that
    # combination is >= mindur ms run at the same time, over the whole SoC (scope=all) or per core class (scope=class:
    # CPU_P / CPU_E separately). One AddCumulative (demand 1) over the existing optional (op, combination) intervals.
    _cr = os.environ.get("XPURT_CPSAT_CORUN")
    if _cr:
        cfg = dict(kv.split("=") for kv in _cr.split(",") if "=" in kv)
        cap_c = int(cfg.get("cap", 2)); minw = int(cfg.get("minw", 4))
        mind = int(float(cfg.get("mindur", 0.0)) * int(m.get("scale", 1000))); scope = cfg.get("scope", "all")
        names = m.get("machine_names") or [str(x) for x in range(len(transfer))]
        groups = {}
        nwide = 0
        for i in range(n):
            for c in range(n_combos):
                b = combo_lit[i][c]
                if b is None or len(combo_machines[c]) < minw or dur[i][c] < mind:
                    continue
                key = "all" if scope == "all" else names[combo_machines[c][0]].split("#")[0]
                iv = model.NewOptionalIntervalVar(start[i], dur_var[i], end[i], b, f"cr{i}_{c}")
                groups.setdefault(key, []).append(iv); nwide += 1
        for key, cr_ivs in groups.items():      # (renamed in the consolidation: ivs is the power block's map)
            model.AddCumulative(cr_ivs, [1] * len(cr_ivs), cap_c)
        print(f"cpsat corun: cap={cap_c} minw={minw} mindur={mind / int(m.get('scale', 1000))} ms scope={scope}: "
              f"{nwide} wide (op, combination) intervals in {len(groups)} cumulative(s) {sorted(groups)}")

    cmax = model.NewIntVar(0, horizon, "cmax")
    model.AddMaxEquality(cmax, [end[i] for i in targets])

    # A22 (vsros VENTUNO): accelerator arena limit. At most `max` distinct groups (networks whose arenas live in the
    # device's memory) may have any operation on the listed combinations: u_g = OR(lit of op i in g on combo c).
    al = m.get("arena_limit")
    if al:
        us = []
        for gi, ops in enumerate(al["groups"]):
            u = model.NewBoolVar(f"arena_g{gi}")
            for i in ops:
                for c in al["combos"]:
                    b_ = combo_lit[i][c] if c < len(combo_lit[i]) else None
                    if b_ is not None:
                        model.AddImplication(b_, u)
            us.append(u)
        model.Add(sum(us) <= int(al["max"]))

    # case-k1 K1-A5 [D]: the util_cap per-machine cap inside the solve (XPURT_CPSAT_UTILCAP="cap,hyperperiod_ms"): each
    # machine's busy time over the hyperperiod <= cap x hyperperiod, a hard row over the combination literals, so the solver
    # places work under the cap instead of the cap being a post-check on a makespan-optimal placement.
    uc = os.environ.get("XPURT_CPSAT_UTILCAP")
    if uc:
        cap_, hms_ = (float(x) for x in uc.split(","))
        lim_ = int(cap_ * hms_ * int(m.get("scale", 1000)))
        for mi in range(n_machines):
            terms = [dur[i][c] * combo_lit[i][c] for i in range(n) for c in range(n_combos)
                     if combo_lit[i][c] is not None and dur[i][c] > 0 and mi in combo_machines[c]]
            if terms:
                model.Add(sum(terms) <= lim_)

    if "tail" in BOUNDS:
        # cmax is a max over target ends only, so an operation constrains it
        # only through a path to some target. tail[i] is the least work left on
        # the longest such path, hence cmax >= end[i] + tail[i]. For a target
        # itself tail is 0 and this restates AddMaxEquality; upstream it is new
        # information, and it is the only thing tying a non-target operation's
        # end to the objective.
        model.Add(cmax >= lb_cp)
        for i in range(n):
            if tail[i]:
                model.Add(cmax >= end[i] + tail[i])

    if "load" in BOUNDS:
        # Per-machine total work. AddNoOverlap already forbids two operations
        # sharing a machine from overlapping, but the relaxation cannot see
        # that this forces their durations to *sum* inside the schedule. Stated
        # as a linear row over the combination literals it can.
        #
        # Only operations certain to finish by cmax may be counted. Target ops
        # qualify by definition. A periodic op qualifies when its deadline is
        # at or below the static critical-path bound, since cmax >= lb_cp >=
        # max_end[j] then makes its completion by cmax unconditional. Counting
        # every periodic op instead would be plain wrong: their windows run far
        # past cmax (128 ms of periodic work against a 33 ms objective on
        # control_mix_quad), and the bound would exceed the true optimum.
        counted = [is_target[i] or (0 <= max_end[i] <= lb_cp) for i in range(n)]
        for mi in range(n_machines):
            terms, floors = [], []
            for i in range(n):
                if not counted[i]:
                    continue
                for c in range(n_combos):
                    b = combo_lit[i][c]
                    if b is None or dur[i][c] <= 0:
                        continue
                    if mi in combo_machines[c]:
                        terms.append(dur[i][c] * b)
                        floors.append(head[i])
            if not terms:
                continue
            # The machine is idle until the earliest of these could begin, so
            # that offset can be added -- but only when it is safe with an
            # empty selection too, i.e. when cmax >= floor already holds via
            # lb_cp. Otherwise anchor at 0.
            floor = min(floors)
            if floor > lb_cp:
                floor = 0
            model.Add(cmax >= floor + sum(terms))

    # ------------------------------------------------------------------
    # Objective. "makespan" (default) is the original single-stage solve. The
    # slack modes are lexicographic: stage 1 minimises cmax exactly as before,
    # stage 2 holds cmax <= (1 + tol) * stage-1 value and maximises the slack
    # of every periodic instance's last operation(s), normalised by the
    # instance window:
    #     slack_k = (max_end_k - end_k) / (max_end_k - min_start_k)   in [0, 1]
    #   slack_min  maximise min_k slack_k        (the most exposed instance)
    #   slack_sum  maximise sum_k slack_k        (finish every instance early)
    #   slack_lex  slack_min, then slack_sum with min fixed at its optimum
    # Why: with only periodic work cmax is pinned by the last release plus its
    # chain, so every feasible schedule ties at the optimum and stage 1 says
    # nothing about where inside its window each instance ends. An in-order
    # walker then turns an instance parked right at the end of its window, or
    # queued tightly behind a long group on the same core, into a miss as soon
    # as anything ahead of it overruns.
    # slack_unit "norm" (default) scales each instance's slack by its window;
    # "abs" keeps it in time units, so the objective is the largest common
    # delay every instance can absorb -- the quantity that matters when the
    # delay comes from work queued ahead of it overrunning, which is measured
    # in milliseconds whatever the victim's own window is.
    mode = (m.get("objective_mode") or "makespan").lower()
    tol = float(m.get("makespan_tol", 0.0))
    unit = (m.get("slack_unit") or "norm").lower()
    sinks = []                  # computed in makespan mode too, for the report
    for i in range(n):
        if not periodic[i] or max_end[i] < 0 or max_end[i] <= min_start[i]:
            continue
        if any(periodic[v] and max_end[v] == max_end[i] and min_start[v] == min_start[i]
               for v in succ[i]):
            continue
        sinks.append(i)
    if not sinks:
        mode = "makespan"
    W_REF = 10_000_000          # normalised slack is reported in units of 1e-7 of a window
    w_norm = {i: max(1, round(W_REF / (max_end[i] - min_start[i]))) for i in sinks}
    w_sink = w_norm if unit == "norm" else {i: 1 for i in sinks}
    z_hi = max((w_sink[i] * (max_end[i] - min_start[i]) for i in sinks), default=0)
    slack_expr = {i: w_sink[i] * (max_end[i] - end[i]) for i in sinks}

    model.Minimize(cmax)
    hint_snap = None            # hw-suite H12: the complete hint, as a plan (stage-split mode only uses it)

    # Solution hint: a schedule some cheaper method already found. CP-SAT
    # treats it as advice, not constraint — an infeasible hint costs nothing
    # beyond being ignored.
    if m.get("hint_start") and m.get("hint_combo"):
        hs, hc = m["hint_start"], m["hint_combo"]
        hd, he = m.get("hint_dur"), m.get("hint_end")
        # Only hint an operation whose values sit inside their own domains and
        # satisfy end == start + duration. Clamping a value to fit (what this
        # did before) produces an inconsistent assignment that CP-SAT cannot
        # complete, and the whole hint is then thrown away.
        hinted = 0
        for i in range(n):
            s_i = hs[i]
            d_i = hd[i] if hd else None
            e_i = he[i] if he else None
            if d_i is None or e_i is None or e_i != s_i + d_i:
                continue
            if s_i < min_start[i] or e_i > horizon:
                continue
            if max_end[i] >= 0 and e_i > max_end[i] + (m.get("phase_max", 0) if phase_group and phase_group[i] >= 0 else 0):
                continue
            model.AddHint(start[i], s_i)
            model.AddHint(dur_var[i], d_i)
            model.AddHint(end[i], e_i)
            for c in range(n_combos):
                if combo_lit[i][c] is not None:
                    model.AddHint(combo_lit[i][c], 1 if hc[i] == c else 0)
            hinted += 1
        # The objective variable needs hinting too. Leaving it out makes the
        # hint "incomplete" in CP-SAT's terms, and an incomplete hint cannot be
        # adopted as a solution — it is only advice for the search. That one
        # missing variable was the difference between the hint being used and
        # being thrown away.
        if phase_group and hd and he:
            for g in range(len(phase_var)):
                need = 0
                for i in range(n):
                    if phase_group[i] == g and max_end[i] >= 0 and he[i] is not None:
                        need = max(need, he[i] - max_end[i])
                grid = int(m["phase_grid"])
                v = min(int(m["phase_max"]), -(-max(0, need) // grid) * grid)
                model.AddHint(phase_var[g], v)
        if hinted == n:
            model.AddHint(cmax, max(he[i] for i in targets))
            if lean:
                # The machine-class booleans are model variables too; an
                # unhinted one makes the hint incomplete (see above).
                for i in range(n):
                    for k_, kb in enumerate(cls_lit[i]):
                        if kb is not None and kb is not True and not any(kb is combo_lit[i][c] for c in range(n_combos)):
                            model.AddHint(kb, 1 if combo_cls[hc[i]] == k_ else 0)
            hint_snap = {"start": list(hs), "end": list(he), "dur": list(hd),
                         "cmax": max(he[i] for i in targets),
                         "lits": [[(None if combo_lit[i][c] is None else int(hc[i] == c)) for c in range(n_combos)]
                                  for i in range(n)],
                         "phases": [0] * len(phase_var)}   # consolidation: phases unknown for a hint plan (H12 x PHASE not combined)
        print(f"cpsat hint: {hinted}/{n} operations hinted"
              + (" + objective" if hinted == n else " (incomplete: objective not hinted)"))


    T_total = float(m["time_limit"])
    # Stage 1 gets the whole budget in makespan mode, otherwise half; the slack
    # stage(s) share whatever stage 1 did not use.
    split = float(m.get("stage1_share", 0.5)) if mode != "makespan" else 1.0
    # hw-suite H12 (opt-in; both keys are absent from the payload unless their env
    # var is set, so the default path is the cherry-picked c52f7646 behaviour):
    #   coretime (XPURT_CPSAT_CORETIME=1): stage 3, with cmax and the stage-2 slack
    #     values held, minimise the core time sum_i width(combo_i) x dur_i.
    #   stage_split (XPURT_CPSAT_STAGE_SPLIT="a,b,c"): fixed per-stage budgets
    #     a / b / c x time_limit for makespan / slack (shared by its steps) /
    #     core time; no rollover between stages. Implied 0.5,0.25,0.25 by
    #     coretime when unset.
    # Every stage after the first keeps the incoming plan unless it finds a
    # strictly better value of its own objective ("improved" / "kept").
    coretime = bool(int(m.get("coretime", 0)))
    stage_split = m.get("stage_split")
    if stage_split is None and coretime:
        stage_split = [0.5, 0.25, 0.25]
    if stage_split is not None:
        stage_split = [float(x) for x in stage_split]
        split = stage_split[0]
    x2log = stage_split is not None

    def _solver(limit, presolve=True):
        sv = cp_model.CpSolver()
        sv.parameters.max_time_in_seconds = max(0.5, float(limit))
        if not presolve:        # hw-suite H12 stages 2-3: start from the kept plan instead of re-presolving
            sv.parameters.cp_model_presolve = False
        sv.parameters.num_search_workers = int(m["workers"])
        sv.parameters.random_seed = int(m.get("random_seed", 0))
        # CPSAT_LOG=1 turns on the solver's own progress log, which states
        # whether it found the supplied hint complete and feasible — the only
        # reliable way to tell a used hint from a silently-discarded one.
        if os.environ.get("CPSAT_LOG"):
            sv.parameters.log_search_progress = True
        # XPURT_CPSAT_PARAMS (opt-in; unset = unchanged; port of 4e7f653 into the staged solver, every stage):
        # SatParameters in text format merged over the above, e.g. "cp_model_probing_level:0".
        _extra = os.environ.get("XPURT_CPSAT_PARAMS")
        if _extra:
            if hasattr(sv.parameters, "merge_text_format"):      # ortools >= 9.13 (pybind parameters)
                sv.parameters.merge_text_format(_extra)
            else:
                from google.protobuf import text_format
                text_format.Merge(_extra, sv.parameters)
            print(f"cpsat params: {_extra}")
        return sv

    def _snapshot(sv):
        return {"start": [sv.Value(x) for x in start], "end": [sv.Value(x) for x in end],
                "dur": [sv.Value(x) for x in dur_var], "cmax": sv.Value(cmax),
                "lits": [[(None if b is None else sv.Value(b)) for b in row] for row in combo_lit],
                "phases": [sv.Value(v) for v in phase_var]}

    def _rehint(snap, extra=()):
        model.ClearHints()
        for i in range(n):
            model.AddHint(start[i], snap["start"][i])
            model.AddHint(end[i], snap["end"][i])
            model.AddHint(dur_var[i], snap["dur"][i])
            for c, b in enumerate(combo_lit[i]):
                if b is not None:
                    model.AddHint(b, snap["lits"][i][c])
        model.AddHint(cmax, snap["cmax"])
        for var, val in extra:
            model.AddHint(var, val)

    def _slacks(snap):          # in the objective's own unit
        return {i: w_sink[i] * (max_end[i] - snap["end"][i]) for i in sinks}

    def _report(snap):          # always both: normalised min / sum and absolute min (time units)
        if not sinks:
            return {}
        nrm = [w_norm[i] * (max_end[i] - snap["end"][i]) / W_REF for i in sinks]
        return {"slack_min": min(nrm), "slack_sum": sum(nrm),
                "slack_abs_min": min(max_end[i] - snap["end"][i] for i in sinks)}

    def _ctime(snap):           # core time of a plan: sum of width x duration (integer us)
        return sum(len(combo_machines[c]) * dur[i][c]
                   for i in range(n) for c in range(n_combos)
                   if snap["lits"][i][c] and dur[i][c] > 0)

    def _x2line(**kw):          # parseable per-stage record (hw-suite H12)
        if x2log:
            print("x2stage " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)

    t0 = time.time()
    solver = _solver(T_total * split)
    status = solver.Solve(model)
    name = solver.StatusName(status)
    stages = [{"stage": "makespan", "status": name, "wall": round(time.time() - t0, 3)}]
    out = {"status": name, "objective_mode": mode}
    snap = None
    if m.get("aper_horizon") is not None:
        out["horizon"] = horizon - 1
        out["horizon_sum_of_max"] = horizon_sum_of_max - 1
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        snap = _snapshot(solver)
        out["objective"] = solver.ObjectiveValue()
        out["best_bound"] = solver.BestObjectiveBound()
        stages[-1]["cmax"] = snap["cmax"]
        stages[-1].update(_report(snap))
    _x2line(stage=1, name="makespan", status=name, result="found" if snap is not None else "none",
            obj=(snap["cmax"] if snap is not None else "na"), wall=stages[-1]["wall"])
    # hw-suite H12 [D]: in stage-split mode a stage-1 run that finds nothing keeps the previous plan, which is the
    # complete warm-start hint (x's own fallback plan); the later stages start from it with cmax <= its cmax. If
    # none of them improves it, the solve returns no schedule and run_xpurt_schedule falls back to that same hint
    # exactly as x does. Later stages run without presolve (it took ~94 s of the 120 s on the K3 P3 n14 model).
    from_hint = False
    if snap is None and stage_split is not None and hint_snap is not None:
        snap, from_hint = hint_snap, True
        _x2line(stage=1, name="makespan", status=name, result="hint_start", obj=snap["cmax"])
    late_presolve = stage_split is None

    zmin = None
    if snap is not None and mode == "latency":
        # k1-lightrung3 (opt-in): lexicographic stage 2 -- cmax held at <= (1 + tol) x its stage-1 value, then minimise the
        # summed end of the instance-final operations of the XPURT_CPSAT_LAT_NETS networks (their release -> end latency, as
        # releases are fixed), hinted with the stage-1 schedule. Every stage-1 constraint (windows, cap, edges) stays.
        lat_set = set(m.get("lat_ops") or [])
        lat_sinks = [i for i in lat_set if not any(v in lat_set for v in succ[i])]
        cap = snap["cmax"] if tol <= 0 else int(snap["cmax"] * (1.0 + tol))
        rec = {"stage": "latency", "n_ops": len(lat_sinks)}
        if lat_sinks:
            model.Add(cmax <= cap)
            _rehint(snap)
            model.Minimize(sum(end[i] for i in lat_sinks))
            left = T_total - (time.time() - t0)
            sv = _solver(left)
            ts = time.time()
            st2 = sv.Solve(model)
            rec.update(status=sv.StatusName(st2), wall=round(time.time() - ts, 3),
                       lat_sum_stage1=int(sum(snap["end"][i] for i in lat_sinks)))
            if st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                snap = _snapshot(sv)
                rec.update(cmax=snap["cmax"], lat_sum=int(sum(snap["end"][i] for i in lat_sinks)), bound=sv.BestObjectiveBound())
        else:
            rec["status"] = "NO_LAT_OPS"
        stages.append(rec)
        out["objective"] = snap["cmax"]
    elif snap is not None and mode != "makespan":
        cap = snap["cmax"] if tol <= 0 else (horizon if tol == float("inf")
                                             else int(snap["cmax"] * (1.0 + tol)))
        model.Add(cmax <= cap)
        zmin = model.NewIntVar(0, z_hi, "slack_min")
        for i in sinks:
            model.Add(zmin <= slack_expr[i])
        steps = {"slack_min": ["min"], "slack_sum": ["sum"], "slack_lex": ["min", "sum"]}.get(mode)
        if steps is None:
            raise SystemExit(f"unknown objective_mode {mode!r}")
        t2 = time.time()
        for k, step in enumerate(steps):
            sl = _slacks(snap)
            _rehint(snap, [(zmin, min(sl.values()))])
            if step == "min":
                model.Maximize(zmin)
            else:
                model.Maximize(sum(slack_expr[i] for i in sinks))
            if stage_split is None:
                left = T_total - (time.time() - t0)
            else:
                left = stage_split[1] * T_total - (time.time() - t2)
            sv = _solver(left / (len(steps) - k), presolve=late_presolve)
            ts = time.time()
            st2 = sv.Solve(model)
            rec = {"stage": f"slack_{step}", "status": sv.StatusName(st2),
                   "wall": round(time.time() - ts, 3)}
            if stage_split is None:
                if st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                    snap = _snapshot(sv)
                    sl = _slacks(snap)
                    rec.update(cmax=snap["cmax"], bound=sv.BestObjectiveBound(), **_report(snap))
                    if step == "min":       # freeze the min before maximising the sum
                        model.Add(zmin >= min(sl.values()))
            else:
                # H12: keep the incoming plan unless this step strictly improves its own value.
                f = (min if step == "min" else sum)
                before = f(_slacks(snap).values())
                after = None
                if st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                    cand = _snapshot(sv)
                    after = f(_slacks(cand).values())
                    if after > before:
                        snap = cand
                rec["result"] = "improved" if (after is not None and after > before) else "kept"
                rec.update(cmax=snap["cmax"], bound=(sv.BestObjectiveBound() if after is not None else None),
                           **_report(snap))
                if step == "min":           # freeze the min (of the plan kept) before the sum
                    model.Add(zmin >= min(_slacks(snap).values()))
                _x2line(stage=2, name=f"slack_{step}", status=rec["status"], result=rec["result"],
                        obj_before=before, obj_after=(after if after is not None else "na"),
                        unit=unit, wall=rec["wall"])
            stages.append(rec)
        out["objective"] = snap["cmax"]
    elif stage_split is not None:
        _x2line(stage=2, name="slack", status="SKIPPED", result="kept",
                reason=("no stage-1 plan" if snap is None else "objective_mode makespan"))

    if coretime and snap is not None:
        # Stage 3 (hw-suite H12 (a)): hold cmax and every slack value of the plan
        # kept by stage 2 (no slack loss), minimise sum_i width x duration.
        out["stage2_start"] = list(snap["start"])
        out["stage2_combo"] = [next(c for c in range(n_combos) if snap["lits"][i][c]) for i in range(n)]
        if mode == "makespan":
            model.Add(cmax <= snap["cmax"])
        else:
            sl = _slacks(snap)
            model.Add(zmin >= min(sl.values()))
            model.Add(sum(slack_expr[i] for i in sinks) >= sum(sl.values()))
        ct_expr = sum(len(combo_machines[c]) * dur[i][c] * combo_lit[i][c]
                      for i in range(n) for c in range(n_combos)
                      if combo_lit[i][c] is not None and dur[i][c] > 0)
        _rehint(snap, [(zmin, min(_slacks(snap).values()))] if zmin is not None else [])
        model.Minimize(ct_expr)
        sv = _solver(stage_split[2] * T_total, presolve=late_presolve)
        ts = time.time()
        st3 = sv.Solve(model)
        before, after = _ctime(snap), None
        rec = {"stage": "coretime", "status": sv.StatusName(st3), "wall": round(time.time() - ts, 3)}
        if st3 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            cand = _snapshot(sv)
            after = _ctime(cand)
            if after < before:
                snap = cand
        rec["result"] = "improved" if (after is not None and after < before) else "kept"
        rec.update(cmax=snap["cmax"], coretime_before=before, coretime=_ctime(snap),
                   bound=(sv.BestObjectiveBound() if after is not None else None), **_report(snap))
        stages.append(rec)
        _x2line(stage=3, name="coretime", status=rec["status"], result=rec["result"],
                obj_before=before, obj_after=(after if after is not None else "na"), wall=rec["wall"])
        out["objective"] = snap["cmax"]
    elif coretime:
        _x2line(stage=3, name="coretime", status="SKIPPED", result="kept", reason="no stage-1 plan")
    if x2log:
        post = [r for r in stages[1:] if "result" in r]
        n_imp = sum(r["result"] == "improved" for r in post)
        _x2line(summary=1, improved=n_imp, kept=sum(r["result"] == "kept" for r in post),
                coretime_final=(_ctime(snap) if snap is not None else "na"), from_hint=int(from_hint))
        if from_hint:
            if n_imp == 0:      # nothing improved the hint: return "no schedule" -> x's hint fallback, unchanged
                snap = None
                out.pop("objective", None)
            else:               # a later stage improved the hint: return that plan (labelled in the log)
                last = [r for r in post if r["result"] == "improved"][-1]
                out["status"] = name = last["status"]
                out["objective"] = snap["cmax"]
                out["best_bound"] = 0
                out["from_hint"] = True

    wall = time.time() - t0
    out["wall"] = wall
    out["stages"] = stages
    out["n_slack_sinks"] = len(sinks)
    if snap is not None and phase_group:
        out["phases"] = {nn: int(snap["phases"][g]) for g, nn in enumerate(m["phase_names"])}
        out["phase_of"] = [m["phase_names"][g] if g >= 0 else None for g in phase_group]
    if snap is not None:
        out["start"] = snap["start"]
        out["combo"] = [next(c for c in range(n_combos) if snap["lits"][i][c])
                        for i in range(n)]
    json.dump(out, open(outp, "w"))
    out["slack_unit"] = unit
    out["guard"] = guard
    print(f"cpsat status={name} wall={wall:.1f}s mode={mode}/{unit} "
          + " | ".join(f"{r['stage']}:{r['status']}"
                       + (f" cmax={r['cmax']} min={r.get('slack_min', 0):.4f} sum={r.get('slack_sum', 0):.2f}"
                          f" absmin={r.get('slack_abs_min', 0)}"
                          + (f" lat_sum {r.get('lat_sum_stage1')} -> {r.get('lat_sum')}" if r.get("stage") == "latency" else "")
                          if "cmax" in r else "") for r in stages))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
