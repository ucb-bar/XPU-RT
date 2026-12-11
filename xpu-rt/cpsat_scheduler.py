"""CP-SAT backend: the same scheduling problem as a constraint model.

Why bother when there is already a MILP: this is a disjunctive no-overlap
problem, and the MILP encodes "these two ops cannot overlap" with a big-M
plus an ordering boolean *per pair* — the thing that makes the model
1.46M constraints on a 1751-op workload. CP-SAT has interval variables and a
native `AddNoOverlap` propagator, so the same statement costs one interval per
op and one constraint per machine rather than O(N^2) rows.

OR-Tools is not installed in the scheduler's own environment (it needs a newer
numpy and protobuf than that environment pins), so this module talks to it out
of process: dump the workload as JSON, run `_cpsat_solve.py` under whatever
interpreter has ortools, read the assignment back. `XPURT_CPSAT_PYTHON` names
that interpreter.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import subprocess
import tempfile
import time

import numpy as np

from schedule_decoder import DecoderContext

_SOLVER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "_cpsat_solve.py")
# CP-SAT is integral: durations are milliseconds as floats, so scale to
# integer microseconds. Anything finer buys nothing at these magnitudes and
# costs the solver domain size.
_SCALE = 1000

# Details of the most recent solve (status, objective, proven bound, wall).
# `cpsat_schedule` has to keep returning bare (t, alpha) — that is the contract
# every other solver in this repo uses — so the provenance goes here instead of
# into the return value. Without it a time-limited FEASIBLE answer at a 4x
# optimality gap is indistinguishable from a proven OPTIMAL one.
LAST_SOLVE: dict = {}
LAST_PHASES: dict = {}   # k1-gran: network -> chosen release phase (ms) under XPURT_CPSAT_PHASE
# What the opt-in model guards (XPURT_DROP_PENALTY_OPTIONS, XPURT_CPSAT_APER_HORIZON) did to the
# last payload; run_xpurt_schedule copies it into the schedule metadata. Empty when neither is set.
LAST_GUARDS: dict = {}

# Milliseconds -> integer microseconds, rounded outwards. The epsilon absorbs
# binary-representation noise so an exact 3.0 ms does not become 3001 us.
_EPS = 1e-9


def _ceil(v: float) -> int:
    return int(math.ceil(float(v) * _SCALE - _EPS))


def _floor(v: float) -> int:
    return int(math.floor(float(v) * _SCALE + _EPS))


def _integerize(ctx, t, alpha, dur_int) -> tuple[list[int], list[int]] | None:
    """Re-lay a float schedule on the integer microsecond grid CP-SAT uses.

    Rounding each start and each duration independently is not safe: two
    operations that abut exactly in float can end up overlapping by one
    microsecond once rounded, which makes the whole hint infeasible — and
    CP-SAT reports a complete-but-infeasible hint and falls back to its own
    search. This replays the schedule in the solver's own arithmetic, keeping
    the machine assignment and the relative order and pushing each operation to
    the first integer instant where its predecessors are done and its machine
    is free. Returns None if an operation cannot be placed inside its window.
    """
    n, n_combos = ctx.n, ctx.n_combos
    combos = [int(np.argmax(row)) for row in alpha]
    order = sorted(range(n), key=lambda i: (float(t[i]), i))
    machine_free: dict = {}
    starts = [0] * n
    ends = [0] * n
    for i in order:
        c = combos[i]
        d = dur_int[i][c]
        if d < 0:
            return None
        floor = _ceil(t[i])
        floor = max(floor, _ceil(ctx.min_start[i]))
        # Precedence in the CP-SAT model includes the transfer from the
        # predecessor's first machine (build_payload's "transfer", rounded the
        # same way). Without it the replay kept only end[p] -> start[i]; the
        # outward rounding of durations then let a successor start a few us
        # inside its transfer gap, CP-SAT reported the hint "complete, but
        # infeasible" and solved cold (53 such edges on a 678-op, 16-unit
        # workload whose float schedule met every deadline: hetero_scale).
        for p in ctx.pred[i]:
            # Charge the same integer transfer the CP model charges on this edge
            # (transfer[first_machine[c_p]][first_machine[c]], rounded to the us
            # grid). Without it a schedule with a nonzero hand-off table (K3
            # scheduler.handoff_ms) replays without its hand-offs, and CP-SAT
            # reports the hint complete but infeasible.
            tt = int(round(float(ctx.transfer[ctx.first_machine[combos[p]]][ctx.first_machine[c]]) * _SCALE))
            floor = max(floor, ends[p] + tt)
        # A combination occupies EVERY machine in it, so availability has to be
        # tracked per machine. Keying it by the FIRST machine of each
        # conflicting combination cannot express "CPU_P#1 is busy": once
        # sibling-core combinations exist -- ['CPU_P#0'], ['CPU_P#0','CPU_P#1'],
        # ['CPU_P#1'] -- the two-core group reports P#0 while the singleton
        # reports P#1, so the group's occupancy of P#1 goes unrecorded. The
        # replay then packs operations that genuinely collide, drifts from the
        # schedule it is meant to reproduce, and overruns a periodic window
        # (4.76 ms on the 295-op control_mix gempair workload), at which point
        # the whole hint is discarded and the "warm" solve is a cold one.
        for mm in ctx.combos[c]:
            floor = max(floor, machine_free.get(mm, 0))
        starts[i], ends[i] = floor, floor + d
        if np.isfinite(ctx.max_end[i]) and ends[i] > _floor(ctx.max_end[i]) + _phase_slack():
            if os.environ.get("XPURT_HINT_DEBUG"):
                print(f"  cpsat hint replay: {getattr(ctx.ops[i], 'operation_name', i)} ends {ends[i] / _SCALE:.3f} > "
                      f"window end {ctx.max_end[i]:.3f} (hint start {float(t[i]):.3f}, combo {ctx.combos[c]})", flush=True)
            return None
        for mm in ctx.combos[c]:
            machine_free[mm] = max(machine_free.get(mm, 0), ends[i])
    return starts, ends


def _phase_slack():
    """k1-gran: with XPURT_CPSAT_PHASE a hint may sit up to the phase maximum past an op's unshifted window"""
    ph = os.environ.get("XPURT_CPSAT_PHASE")
    return int(round(float(ph.split(":")[0]) * _SCALE)) if ph else 0
def _penalty_options(ctx) -> list[list[int]]:
    """Per op, the combinations priced as unsupported. First idiom, profile_loader's: best_real + min(COMBO_PENALTY_CAP_MS, COMBO_PENALTY_MULT * best_real),
    where best_real is the op's cheapest option. Matched exactly (relative
    1e-9), so a real but slow option (a 1.1 s fp16 conv on Gemmini against a
    17.7 ms rvv one) is never mistaken for a penalty."""
    from profile_loader import COMBO_PENALTY_CAP_MS, COMBO_PENALTY_MULT
    # Second idiom: the hw-suite kits (k1kit / vqkit / calibrate_h9 / calibrate_h14 fix_sentinels) write an
    # unsupported option as a finite max(10 x H, 10 s). Any option at or above XPURT_DROP_PENALTY_MIN_MS
    # (default 10000 ms) that is not the op's cheapest counts as penalty-priced too.
    big = float(os.environ.get("XPURT_DROP_PENALTY_MIN_MS", "10000"))
    out = []
    for i in range(ctx.n):
        row = ctx.dur[i]
        fin = [float(d) for d in row if np.isfinite(d) and d >= 0]
        if not fin:
            out.append([]); continue
        best = min(fin)
        pen = best + min(COMBO_PENALTY_CAP_MS, COMBO_PENALTY_MULT * (best or 1.0))
        out.append([c for c in range(ctx.n_combos)
                    if np.isfinite(row[c]) and float(row[c]) > best
                    and (abs(float(row[c]) - pen) <= 1e-9 * max(1.0, pen) or float(row[c]) >= big)])
    return out


def _aper_horizon(ctx, model, mode: str, margin: float, restrict_to_nonperiodic: bool) -> dict:
    """XPURT_CPSAT_APER_HORIZON: an upper bound for the one-shot (aperiodic)
    ops' domain that a feasible schedule always fits under, in place of the
    sum of every op's largest duration.

      worst : H_p + sum over aperiodic ops of their largest remaining option
              + their largest incoming transfer, where H_p is the last periodic
              deadline. Every periodic instance is done by H_p, so running the
              one-shot ops serially after it, each on any option, is feasible
              whatever the periodic work does to them.
      greedy: margin x the aperiodic makespan of a feasible list schedule,
              floored at H_p. The schedule is the warm-start hint when one was
              integerised (it is feasible in the integer model), else a naive
              periodic-first list schedule (heft_edf with every periodic op
              lifted: periodic ops by deadline on their fastest free option,
              one-shot ops backfilled).
      auto  : min(worst, greedy), but never below the greedy schedule's own
              aperiodic makespan, so a feasible solution is always inside.
    """
    dur = model["dur"]
    aper = [i for i in range(ctx.n) if not ctx.periodic[i]]
    pmax = max((v for v in model["max_end"] if v >= 0), default=0)
    info = {"mode": mode, "margin": margin, "H_p": pmax / _SCALE}
    if not aper:
        info["note"] = "no aperiodic ops; horizon unchanged"
        return info
    tr = model["transfer"]
    tmax = max((max(r) for r in tr), default=0) if tr else 0
    worst = pmax + sum(max(d for d in dur[i] if d >= 0) + (tmax if ctx.pred[i] else 0)
                       for i in aper if any(d >= 0 for d in dur[i]))
    info["worst"] = worst / _SCALE
    g_end, g_src = None, None
    if "hint_end" in model:
        g_end = max(model["hint_end"][i] for i in aper)
        g_src = "hint"
    elif ctx.n > int(os.environ.get("XPURT_CPSAT_APER_GREEDY_MAX_OPS", "20000")):
        info["greedy_skipped"] = (f"no hint and {ctx.n} ops > XPURT_CPSAT_APER_GREEDY_MAX_OPS; "
                                  f"the list schedule costs minutes at this size")
    else:
        try:
            from metaheuristics import heft_edf_schedule
            t, al = heft_edf_schedule(ctx.workload, gate=float("inf"),
                                      restrict_to_nonperiodic=restrict_to_nonperiodic,
                                      core_time_price=None)
            placed = _integerize(ctx, t, al, dur)
            if placed is not None:
                g_end = max(placed[1][i] for i in aper)
                g_src = "periodic-first list schedule"
        except Exception as e:                          # noqa: BLE001
            info["greedy_error"] = f"{type(e).__name__}: {e}"
    if g_end is not None:
        greedy = max(pmax, int(math.ceil(g_end * margin)))
        info.update(greedy=greedy / _SCALE, greedy_makespan=g_end / _SCALE, greedy_source=g_src)
    if mode == "worst" or g_end is None:
        bound = worst
        if mode != "worst":
            info["note"] = "no feasible greedy schedule; using worst"
    elif mode == "greedy":
        bound = greedy
    else:
        bound = min(worst, greedy)
        if bound < g_end:
            bound = greedy
    info["bound"] = bound / _SCALE
    info["bound_int"] = int(bound)
    return info


def _start_slack(ctx, model: dict, path: str) -> dict:
    """hw-suite H26 (b): model["start_slack"] = {"guard": [[op, m_int], ...], "pred_ops": [...]} from the margins file."""
    import hashlib
    raw = open(path, "rb").read()
    cfg = json.loads(raw)
    margins = {str(k): float(v) for k, v in cfg["margins_ms"].items()}
    pred_mode = cfg.get("pred", "nonperiodic")
    if pred_mode not in ("nonperiodic", "unguarded"):
        raise ValueError(f"XPURT_START_SLACK_MARGINS: pred {pred_mode!r}: expected nonperiodic or unguarded")
    names = list(getattr(ctx.workload, "job_names", []) or [])
    nets = sorted(margins, key=len, reverse=True)

    def net_of(i):
        jid = getattr(ctx.ops[i], "job_id", None)
        jn = names[jid] if jid is not None and jid < len(names) and isinstance(names[jid], str) else ""
        return next((n for n in nets if jn.startswith(n) and jn[len(n):].isdigit()), None)

    guard, per_net = [], {}
    for i in range(ctx.n):
        net = net_of(i)
        if net is not None and margins[net] > 0:
            guard.append([i, _ceil(margins[net])])
            per_net[net] = per_net.get(net, 0) + 1
    gset = {i for i, _ in guard}
    if pred_mode == "nonperiodic":
        pred_ops = [j for j in range(ctx.n) if not model["periodic"][j]]
    else:
        pred_ops = [j for j in range(ctx.n) if net_of(j) is None]
    pred_ops = [j for j in pred_ops if j not in gset]
    missing = sorted(set(margins) - set(per_net))
    if missing:
        raise ValueError(f"XPURT_START_SLACK_MARGINS: no ops of {missing} in the workload")
    model["start_slack"] = {"guard": guard, "pred_ops": pred_ops}
    return {"file": path, "md5": hashlib.md5(raw).hexdigest(), "margins_ms": margins, "pred": pred_mode,
            "guarded_ops": per_net, "n_pred_ops": len(pred_ops)}


def build_payload(ctx, time_limit: float = 60.0,
                  restrict_to_nonperiodic: bool = True, workers: int = 8,
                  random_seed: int = 0, warm_start=None,
                  verbose: bool = False) -> dict:
    """The JSON model handed to `_cpsat_solve.py`.

    Split out from `cpsat_schedule` so the model can be inspected without an
    ortools interpreter: the two bugs fixed in 95db5778 were both in this
    payload's account of which machines a combination occupies, and neither
    was reachable by a test that could only look at an objective value.
    """
    dur = np.where(np.isfinite(ctx.dur), ctx.dur, -1.0)
    model = {
        "n": ctx.n,
        "n_combos": ctx.n_combos,
        "scale": _SCALE,
        # Round the model's numbers OUTWARDS, never to nearest.
        #
        # `end <= max_end` is enforced on the integer grid, but `evaluate`
        # scores the schedule in the original floats. Rounding a duration to
        # nearest understates it by up to half a microsecond, and minimising
        # makespan pushes periodic operations to end exactly on their deadline,
        # so the integer model was satisfied while the float schedule overran:
        # on control_mix_quad, op34 has duration 0.001251 ms, stored as 1 us,
        # and finished 0.000251 ms past its window -- a real, if tiny, missed
        # deadline that the solver reported as OPTIMAL and valid.
        #
        # Ceiling durations and min_start, and flooring max_end, makes the
        # integer model strictly conservative: satisfying it implies satisfying
        # the float constraint it stands for. Costs at most 1 us per operation.
        "dur": [[_ceil(d) if d >= 0 else -1 for d in row] for row in dur],
        "pred": ctx.pred,
        # Transfer cost is indexed by the *first machine* of each combination,
        # matching how the MILP and the greedy pickers charge it.
        "transfer": [[int(round(float(ctx.transfer[a][b]) * _SCALE))
                      for b in range(len(ctx.machines))]
                     for a in range(len(ctx.machines))],
        "first_machine": ctx.first_machine,
        # Every machine each combination occupies, not just its first: the
        # per-machine no-overlap constraints need the whole set, or a
        # multi-core combination's hold on its non-first cores is invisible.
        "combo_machines": [[ctx.machines.index(mname) for mname in combo]
                           for combo in ctx.combos],
        # xm_test co-run hook (opt-in XPURT_CPSAT_CORUN in _cpsat_solve.py): machine names for per-class scopes.
        "machine_names": [str(mname) for mname in ctx.machines],
        "conflict": [[bool(x) for x in row] for row in ctx.conflict],
        "min_start": [_ceil(v) for v in ctx.min_start],
        "max_end": [_floor(v) if np.isfinite(v) else -1 for v in ctx.max_end],
        "periodic": [bool(v) for v in ctx.periodic],
        "restrict_to_nonperiodic": bool(restrict_to_nonperiodic),
        "time_limit": float(time_limit),
        "workers": int(workers),
        "random_seed": int(random_seed),
        # XPURT_CPSAT_OBJECTIVE = makespan (default) | slack_min | slack_sum |
        # slack_lex; XPURT_CPSAT_MAKESPAN_TOL = how far stage 2 may let cmax
        # grow past the stage-1 value (0 = keep it optimal, "inf" = free).
        "objective_mode": os.environ.get("XPURT_CPSAT_OBJECTIVE", "makespan"),
        "makespan_tol": float(os.environ.get("XPURT_CPSAT_MAKESPAN_TOL", "0")),
        # XPURT_CPSAT_SLACK_UNIT = norm (slack / window, default) | abs (time).
        "slack_unit": os.environ.get("XPURT_CPSAT_SLACK_UNIT", "norm"),
        # XPURT_CPSAT_GUARD = sigma >= 1: every op reserves sigma x its duration
        # on its machines (overrun guard band); 1 = off.
        "guard": float(os.environ.get("XPURT_CPSAT_GUARD", "1.0")),
    }
    # A22 (vsros VENTUNO): XPURT_ARENA_LIMIT="PREFIX:MAX:net1,net2,..." -- at most MAX of the listed networks may put
    # any operation on a combination of machines named PREFIX# (e.g. HTP:2:viplanner,da2_depth,clipseg: our htp
    # backend holds at most two of these arenas in one process). Networks are matched by job-name prefix.
    _al = os.environ.get("XPURT_ARENA_LIMIT")
    if _al:
        pref, mx, nets = _al.split(":", 2)
        nets = sorted([x for x in nets.split(",") if x], key=len, reverse=True)
        names = list(getattr(ctx, "job_names", None) or getattr(getattr(ctx, "workload", None), "job_names", None) or [])
        groups = {n_: [] for n_ in nets}
        for i, op in enumerate(ctx.ops):
            jid = getattr(op, "job_id", None)
            job = names[jid] if (jid is not None and 0 <= jid < len(names)) else ""
            for n_ in nets:
                if job.startswith(n_):
                    groups[n_].append(i)
                    break
        hcombos = [c for c, combo in enumerate(ctx.combos) if any(str(mm).startswith(pref + "#") for mm in combo)]
        model["arena_limit"] = {"max": int(mx), "combos": hcombos, "groups": [g for g in groups.values() if g]}
        if verbose:
            print(f"  cpsat: arena limit {pref} <= {mx} of {[n_ for n_ in nets if groups[n_]]} ({len(hcombos)} combos)")
    # k1-lightrung3 (opt-in): XPURT_CPSAT_LAT_NETS="net1,net2,..." -- the operations of these networks (job-name prefix) whose
    # instance-final end is minimised in the "latency" objective stage (XPURT_CPSAT_OBJECTIVE=latency): makespan first, then,
    # with cmax held at its stage-1 value, the sum of those instances' ends (= their release -> end latencies, releases fixed).
    _ln = os.environ.get("XPURT_CPSAT_LAT_NETS")
    if _ln:
        nets_l = sorted([x for x in _ln.split(",") if x], key=len, reverse=True)
        names_l = list(getattr(ctx, "job_names", None) or getattr(getattr(ctx, "workload", None), "job_names", None) or [])
        lat_ops = []
        for i, op in enumerate(ctx.ops):
            jid = getattr(op, "job_id", None)
            job = names_l[jid] if (jid is not None and 0 <= jid < len(names_l)) else ""
            if any(job.startswith(n_) for n_ in nets_l):
                lat_ops.append(i)
        model["lat_ops"] = lat_ops
        if verbose:
            print(f"  cpsat: latency objective over {len(lat_ops)} ops of {nets_l}")
    # k1-gran (Dima 2026-12-04, solver step 3), opt-in: XPURT_CPSAT_PHASE="MAX_MS:GRID_MS[:net1,net2]" -- a release
    # offset per periodic network (0..MAX on a GRID grid) as a decision variable: every instance's window
    # [k P + phi, k P + phi + W] (end also <= the hyperperiod). Default: every network with >= 2 instances.
    _ph = os.environ.get("XPURT_CPSAT_PHASE")
    if _ph:
        parts = _ph.split(":")
        pmax, pgrid = float(parts[0]), float(parts[1])
        want = set(x for x in parts[2].split(",") if x) if len(parts) > 2 and parts[2] else None
        names = list(getattr(ctx, "job_names", None) or getattr(getattr(ctx, "workload", None), "job_names", None) or [])
        # network of a job = the longest listed name that the job name extends by digits only (network names may end
        # in digits: stu_dg5, mpc_n64); without a list, every job name minus its trailing instance number is offered
        # only when unambiguous (the list form is the reliable one)
        cand = sorted(want, key=len, reverse=True) if want else None
        net_of = {}
        for i, op in enumerate(ctx.ops):
            jid = getattr(op, "job_id", None)
            job = names[jid] if (jid is not None and 0 <= jid < len(names)) else ""
            if cand is not None:
                net_of[i] = next((x for x in cand if job.startswith(x) and job[len(x):].isdigit()), "")
            else:
                net_of[i] = job.rstrip("0123456789")
        cnt = {}
        for i, nn in net_of.items():
            if ctx.periodic[i]:
                cnt.setdefault(nn, set()).add(getattr(ctx.ops[i], "job_id", None))
        nets_ph = sorted(nn for nn, js in cnt.items() if len(js) >= 2 and (want is None or nn in want))
        gid = {nn: g for g, nn in enumerate(nets_ph)}
        model["phase_group"] = [gid.get(net_of[i], -1) if ctx.periodic[i] else -1 for i in range(ctx.n)]
        model["phase_names"] = nets_ph
        model["phase_max"] = int(round(pmax * _SCALE))
        model["phase_grid"] = max(1, int(round(pgrid * _SCALE)))
        hyper = os.environ.get("XPURT_CPSAT_PHASE_HYPER")
        model["phase_hmax"] = int(round(float(hyper) * _SCALE)) if hyper else -1
        if verbose:
            print(f"  cpsat: release phases 0..{pmax} ms / {pgrid} ms for {nets_ph}")
    # power-pareto (2026-12-03): XPURT_POWER_CONSTRAINTS=path.json {"profile": hardware.power_profile, "H_ms": H,
    # "peak_cap_W": W or null, "energy_cap_W": W or null}: per (op, combination) the profiled energy of the op's network
    # at that placement (power_budget.placement_key), split over the job's ops by duration, and its active power
    # (energy / the job's time there). peak_cap_W bounds the summed active power of overlapping dispatches (CP-SAT
    # cumulative over the optional intervals; one hyperperiod, no wrap-around), energy_cap_W the dynamic mean power over
    # H (epsilon constraint). Static (in-use) power is the caller's: pass caps net of it. Unset = no change.
    _pc = os.environ.get("XPURT_POWER_CONSTRAINTS")
    if _pc:
        import power_budget as _pb
        P = json.load(open(_pc))
        prof = P.get("profile") or {}
        names = list(getattr(ctx, "job_names", None) or getattr(getattr(ctx, "workload", None), "job_names", None) or [])
        idents = sorted(prof, key=len, reverse=True)
        jid_of = [getattr(op, "job_id", None) for op in ctx.ops]
        keys = [_pb.placement_key("+".join(combo)) for combo in ctx.combos]
        tot = {}
        for i in range(ctx.n):
            for c in range(ctx.n_combos):
                if model["dur"][i][c] >= 0:
                    tot[(jid_of[i], c)] = tot.get((jid_of[i], c), 0) + model["dur"][i][c]
        e_uJ = [[0] * ctx.n_combos for _ in range(ctx.n)]
        dem_mW = [[0] * ctx.n_combos for _ in range(ctx.n)]
        missing = set()
        for i in range(ctx.n):
            jid = jid_of[i]
            job = names[jid] if (jid is not None and 0 <= jid < len(names)) else ""
            ident = next((x for x in idents if job == x or (job.startswith(x) and job[len(x):].isdigit())), None)
            for c in range(ctx.n_combos):
                d = model["dur"][i][c]
                if d < 0:
                    continue
                ent = _pb._profile_entry(prof, ident, keys[c][0], keys[c][1]) if ident else None
                if ent is None:
                    missing.add((job.rstrip("0123456789"), keys[c]))
                    continue
                t = max(1, tot[(jid, c)])
                E = float(ent["energy_mJ"])                           # mJ per job
                e_uJ[i][c] = int(round(1e3 * E * d / t))
                dem_mW[i][c] = int(round(1e3 * E / (t / _SCALE)))     # mJ / ms = W
        H = float(P["H_ms"])
        model["power"] = {"energy_uJ": e_uJ, "demand_mW": dem_mW,
                          "peak_cap_mW": None if P.get("peak_cap_W") is None else int(round(1e3 * float(P["peak_cap_W"]))),
                          "energy_cap_uJ": None if P.get("energy_cap_W") is None else int(round(1e3 * float(P["energy_cap_W"]) * H))}
        if verbose:
            print(f"  cpsat: power constraints peak {P.get('peak_cap_W')} W, mean {P.get('energy_cap_W')} W; "
                  f"unprofiled (network, placement): {sorted(missing)[:12]}")
    # hw-suite H12 (opt-in; keys absent unless set, so the default payload is unchanged):
    # XPURT_CPSAT_CORETIME=1 adds stage 3 (minimise sum width x duration with the
    # stage-2 slack held); XPURT_CPSAT_STAGE_SPLIT="a,b,c" fixes the per-stage budgets.
    if os.environ.get("XPURT_CPSAT_CORETIME", "") not in ("", "0"):
        model["coretime"] = 1
    if os.environ.get("XPURT_CPSAT_STAGE_SPLIT"):
        model["stage_split"] = [float(x) for x in os.environ["XPURT_CPSAT_STAGE_SPLIT"].split(",")]
    if warm_start is not None:
        ws_t, ws_alpha = warm_start
        # A hint has to be *complete and self-consistent* to be usable: CP-SAT
        # completes a partial assignment itself, and if that completion is
        # infeasible it drops the hint silently. Hinting only start + the
        # combination booleans left duration and end unhinted and broke
        # end == start + duration, so the hint was discarded and the "warm"
        # arm was just a cold solve. Send all four, from the same schedule.
        combos = [int(np.argmax(row)) for row in ws_alpha]
        dur_int = model["dur"]
        placed = _integerize(ctx, ws_t, ws_alpha, dur_int)
        if placed is None:
            if verbose:
                print("  cpsat: warm start does not fit the integer model; "
                      "solving cold")
        else:
            starts, ends = placed
            model["hint_start"] = starts
            model["hint_combo"] = combos
            model["hint_dur"] = [dur_int[i][combos[i]] for i in range(ctx.n)]
            model["hint_end"] = ends
    # Opt-in model guards (Q675). Both unset: the payload is byte-identical.
    guards = {}
    if os.environ.get("XPURT_DROP_PENALTY_OPTIONS") == "1":
        pen = _penalty_options(ctx)
        hc = model.get("hint_combo")
        dropped = kept_for_hint = 0
        for i, cs in enumerate(pen):
            real = [c for c in range(ctx.n_combos) if model["dur"][i][c] >= 0 and c not in cs]
            if not real:
                continue                     # no supported option: keep the penalised ones
            for c in cs:
                if hc is not None and hc[i] == c:
                    kept_for_hint += 1       # the hint sits on it; dropping would void the hint
                    continue
                model["dur"][i][c] = -1
                dropped += 1
        guards["drop_penalty_options"] = {"dropped": dropped, "kept_for_hint": kept_for_hint,
                                          "ops_with_penalty": sum(1 for cs in pen if cs)}
    _ah = os.environ.get("XPURT_CPSAT_APER_HORIZON")
    if _ah:
        mode = _ah.strip().lower()
        if mode in ("1", "on", "default"):
            mode = "auto"
        if mode not in ("auto", "worst", "greedy"):
            raise ValueError(f"XPURT_CPSAT_APER_HORIZON={_ah!r}: expected auto, worst or greedy")
        margin = float(os.environ.get("XPURT_CPSAT_APER_HORIZON_MARGIN", "1.2"))
        info = _aper_horizon(ctx, model, mode, margin, restrict_to_nonperiodic)
        if "bound_int" in info:
            model["aper_horizon"] = info["bound_int"]
        guards["aper_horizon"] = {k: v for k, v in info.items() if k != "bound_int"}
    # hw-suite H26 (b), opt-in: XPURT_START_SLACK_MARGINS=<json> {"margins_ms": {"<net>": m, ...}, "pred": "nonperiodic"}.
    # For every op of a named (periodic) net and every machine its chosen combination occupies, any op of the predecessor set
    # (default: the non-periodic ops) on that machine must end at least m before the op's start (or start after it ends).
    # Unset: nothing is read and the payload is byte-identical.
    _ss = os.environ.get("XPURT_START_SLACK_MARGINS")
    if _ss:
        guards["start_slack"] = _start_slack(ctx, model, _ss)
    _hard = os.environ.get("XPURT_CPSAT_APER_HARD_MS")
    if _hard:      # k1-optab t9 (main [D]): a HARD bound on the one-shot (aperiodic) ops' end = the epoch must fit in the table H
        hb = int(round(float(_hard) * _SCALE))
        model["aper_horizon"] = min(model.get("aper_horizon", hb), hb)
        guards["aper_hard_ms"] = float(_hard)
    LAST_GUARDS.clear()
    LAST_GUARDS.update(guards)
    if guards:
        model["guards"] = guards
        if verbose:
            print(f"  cpsat guards: {json.dumps(guards)}")
    return model


@contextlib.contextmanager
def solve_lock():
    """Opt-in (hw-suite H9 d): XPURT_SOLVE_LOCK=<path> holds flock(2) on <path> (the study's shared solve lock, the
    same lock flock(1) takes) around each CP-SAT subprocess only, so a long agent solve never holds it between its
    CP-SAT calls. Unset = no lock (unchanged)."""
    p = os.environ.get("XPURT_SOLVE_LOCK")
    if not p:
        yield
        return
    fd = os.open(p, os.O_RDONLY | os.O_CREAT, 0o664)
    try:
        t0 = time.time()
        fcntl.flock(fd, fcntl.LOCK_EX)
        w = time.time() - t0
        if w > 1.0:
            print(f"  solve lock: waited {w:.0f} s", flush=True)
        yield
    finally:
        os.close(fd)


def cpsat_available() -> str | None:
    """Path to an interpreter that can import ortools, or None."""
    for cand in (os.environ.get("XPURT_CPSAT_PYTHON"), "python3"):
        if not cand:
            continue
        try:
            r = subprocess.run([cand, "-c", "import ortools"],
                               capture_output=True, timeout=60)
            if r.returncode == 0:
                return cand
        except Exception:
            continue
    return None


def _default_workers() -> int:
    """CP-SAT search workers, overridable with XPURT_CPSAT_WORKERS.

    The default of 8 is a sensible laptop setting but leaves most of a large
    scheduling host idle -- there is no CLI flag for it, so this env var is the
    only way to use one. NOTE the determinism caveat below: with more than one
    worker the result depends on thread interleaving, so a run is reproducible
    only in the sense that any schedule it returns is valid and is verified
    against the deadline separately.
    """
    import os as _os
    try:
        v = int(_os.environ.get("XPURT_CPSAT_WORKERS", "8"))
        return v if v > 0 else 8
    except ValueError:
        return 8


def cpsat_schedule(workload, time_limit: float = 60.0,
                   restrict_to_nonperiodic: bool = True,
                   workers: int = 8, verbose: bool = False,
                   warm_start=None, random_seed: int = 0,
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Solve with CP-SAT. Raises RuntimeError if no ortools interpreter exists.

    Determinism: CP-SAT is only reproducible with `workers=1`. With several
    search workers the result depends on thread interleaving, and repeated
    runs of an identical configuration differ — measured spread on a 242-op
    instance is about +/-1.5 ms on a 46 ms schedule. `random_seed` is passed
    through either way, but it does not make a multi-worker solve
    deterministic.

    `warm_start` is an existing (t, alpha) — typically a greedy schedule — fed
    to CP-SAT as a solution hint. CP-SAT does not have to respect a hint, but
    a feasible one gives it an incumbent immediately instead of spending the
    first part of its budget finding any solution at all, and it bounds the
    search from the start.
    """
    python = cpsat_available()
    if python is None:
        raise RuntimeError(
            "no interpreter with ortools found; set XPURT_CPSAT_PYTHON to one "
            "(e.g. a venv created with `python -m venv && pip install ortools`)")

    ctx = DecoderContext(workload)
    model = build_payload(ctx, time_limit=time_limit,
                          restrict_to_nonperiodic=restrict_to_nonperiodic,
                          workers=(workers if workers != 8 else _default_workers()),
                          random_seed=random_seed,
                          warm_start=warm_start, verbose=verbose)

    # XPURT_SOLVE_DEADLINE_S (opt-in, set by the caller's warm-best path): the payload build can take
    # minutes on a 75k-op workload (the XPURT_CPSAT_APER_HORIZON greedy bound), so the CP-SAT limit is
    # cut again here to what the deadline leaves, counted from XPURT_SOLVE_T0.
    _dl = float(os.environ.get("XPURT_SOLVE_DEADLINE_S", "0") or 0)
    if _dl and os.environ.get("XPURT_SOLVE_T0"):
        import time as _t
        _rem = _dl - (_t.time() - float(os.environ["XPURT_SOLVE_T0"])) - float(
            os.environ.get("XPURT_SOLVE_DEADLINE_MARGIN_S", "120"))
        if _rem < model["time_limit"]:
            if _rem < 5.0:
                raise RuntimeError(f"XPURT_SOLVE_DEADLINE_S: {_rem:.0f} s left after the payload build")
            print(f"  cpsat: time limit cut to {_rem:.0f} s after the payload build (deadline)", flush=True)
            model["time_limit"] = float(_rem)
            time_limit = float(_rem)

    with tempfile.TemporaryDirectory() as td:
        inp, outp = os.path.join(td, "model.json"), os.path.join(td, "sol.json")
        with open(inp, "w") as fh:
            json.dump(model, fh)
        with solve_lock():
            proc = subprocess.run([python, _SOLVER_SCRIPT, inp, outp],
                                  capture_output=True, text=True,
                                  timeout=time_limit + 300)
        if verbose and proc.stdout:
            print(proc.stdout.rstrip())
        if proc.returncode != 0 or not os.path.exists(outp):
            raise RuntimeError(
                f"cpsat solver failed (rc={proc.returncode}): "
                f"{(proc.stderr or '')[-500:]}")
        sol = json.load(open(outp))

    if sol.get("status") in ("INFEASIBLE", "UNKNOWN", "MODEL_INVALID"):
        raise RuntimeError(f"cpsat returned {sol['status']} with no solution")

    t = np.array(sol["start"], dtype=float) / _SCALE
    if sol.get("phases"):            # k1-gran release phases: the chosen offsets move the ops' release / deadline
        LAST_PHASES.clear()
        LAST_PHASES.update({k: v / _SCALE for k, v in sol["phases"].items()})
        for i, op in enumerate(ctx.ops):
            nn = (sol.get("phase_of") or [None] * ctx.n)[i]
            if nn is None:
                continue
            ph = sol["phases"][nn] / _SCALE
            if getattr(op, "min_start_t", None) is not None:
                op.min_start_t = float(op.min_start_t) + ph
            if getattr(op, "max_end_t", None) is not None and np.isfinite(op.max_end_t):
                op.max_end_t = float(op.max_end_t) + ph
        if verbose:
            print(f"  cpsat: chosen release phases (ms) {dict(LAST_PHASES)}")
    alpha = np.zeros((ctx.n, ctx.n_combos))
    for i, c in enumerate(sol["combo"]):
        alpha[i, int(c)] = 1.0
    stage3_check = None
    if "stage2_start" in sol:
        # hw-suite H12 (a) host test (c), enforced: the core-time stage may never
        # add planned window misses vs the stage-2 plan (float model, the same
        # finish > max_end + 1e-6 rule run_xpurt_schedule ranks candidates on).
        def _miss(tt, combo):
            return sum(1 for i, c in enumerate(combo)
                       if np.isfinite(ctx.max_end[i])
                       and float(tt[i]) + float(ctx.dur[i][int(c)]) > float(ctx.max_end[i]) + 1e-6)
        t2 = np.array(sol["stage2_start"], dtype=float) / _SCALE
        m2, m3 = _miss(t2, sol["stage2_combo"]), _miss(t, sol["combo"])
        stage3_check = {"stage2_misses": m2, "stage3_misses": m3, "reverted": m3 > m2}
        print(f"x2stage check=stage3_vs_stage2 stage2_misses={m2} stage3_misses={m3} "
              f"reverted={int(m3 > m2)}", flush=True)
        if m3 > m2:
            t = t2
            alpha = np.zeros((ctx.n, ctx.n_combos))
            for i, c in enumerate(sol["stage2_combo"]):
                alpha[i, int(c)] = 1.0
    LAST_SOLVE.clear()
    LAST_SOLVE.update(
        status=sol["status"],
        objective=sol["objective"] / _SCALE,
        best_bound=sol["best_bound"] / _SCALE,
        gap=((sol["objective"] - sol["best_bound"]) / sol["objective"]
             if sol["objective"] else None),
        wall=sol["wall"],
        time_limit=float(time_limit),
        objective_mode=sol.get("objective_mode", "makespan"),
        stages=sol.get("stages", []),
    )
    if stage3_check is not None:
        LAST_SOLVE["stage3_check"] = stage3_check
    if "horizon" in sol:
        LAST_SOLVE.update(horizon=sol["horizon"] / _SCALE,
                          horizon_sum_of_max=sol["horizon_sum_of_max"] / _SCALE)
    if verbose:
        print(f"  cpsat: status={sol['status']} objective={sol['objective'] / _SCALE:.2f} ms "
              f"bound={sol['best_bound'] / _SCALE:.2f} ms wall={sol['wall']:.1f}s")
    return t, alpha
