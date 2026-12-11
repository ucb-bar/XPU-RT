#!/usr/bin/env python3
"""case-tables (2026-12-03, PRELIMINARY): the XPU-RT tables of the quadruped case study's arms (PREDECLARE.md section 3) at
the pre-declared design speeds, planned with the current VENTUNO Q defaults, and the board-run sets that measure them.

Defaults (XPU-RT xpurt-cap-shed a017e9fb + whisper-npu 18f31335): utilisation cap 0.91 per device (util_cap.py, Q566);
navigation default rung R2, ladder util_cap.vq_nav_ladder (Q580: at each navigation rate the support rate first, then the
rung R2 -> R3; R5 only after every rate), with the case study's rate lists (navigation 25 / 20 / 15 / 10 Hz, support
20 / 15 / 10 / 5 / 2.5 Hz; 0 is not a support step); walker deferral and event work never silently shed (Q576: the
board runs use the walker defaults on --platform vq); the ASR form chosen per mode by the planner (asr_forms.choose,
whisper-npu: NPU encoder + mel / decode on a CPU placement, or whisper.cpp on the A78C x4).

Request at design speed v (every arm): navigation R2 at the smallest table rate >= 12.5 v Hz, support net at the smallest
table rate >= 10 v Hz in V / X, student 50 Hz, split MPC 50 Hz in G / X, the command chain in +C.
Mode table: the first ladder entry whose CP-SAT schedule (run_xpurt_schedule.py, cap on) exists, entries over the cap's
lower bound skipped unsolved (as run_xpurt_schedule walks a spec's fidelity_ladder; here each entry is an as-written spec
because a support rate of 2.5 Hz needs a 400 ms hyperperiod, which a ladder step cannot set).
+C (command composite, loco-compound compound.py generalised with the whisper-npu form choice): the mode's frames with the
command chain (ASR -> 6 parser calls -> grounding, one CLIPSeg@160 pass) inserted into the NPU list with every held deadline
kept and each 100 ms window's NPU busy <= 0.91; accepted when NPU / GPU windows <= 0.91, the A78C team is not over-committed
and the goal (end-of-utterance detection -> grounding end) <= 2000 ms (the pre-declared command deadline); otherwise the
mode's ladder continues below its chosen entry.
Arms:
  pro / rea  per-mode tables above (rea switches them one table frame after arrival; same tables, same command composite)
  static     the X+C ladder entry everywhere, support net on everywhere (E / V -> the V table of that entry, G / X -> its X
             table, +C -> their composites)
  slow       the request kept; per mode (and + C) the highest v' <= v on a 0.05 m/s grid whose speed-scaled request plans
             (and whose composite meets the cap and the deadline); proactive switching
  ref        no cap, isolated in-walker costs of the request (not board-run: over the NPU at 2.0 / 2.5 m/s by design)
  gen_plan_case.py [--jobs 3] -> /scratch2/dima/case_study/tables/{solve/, tabs/<set>/, plan.json}"""
import concurrent.futures as CF
import json
import math
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "loco_compound"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "xpu-rt"))
import util_cap  # noqa: E402
import asr_forms  # noqa: E402
import compound as K  # noqa: E402
import xw_table as xt  # noqa: E402
import mk_solve_case as MS  # noqa: E402

V = "/scratch2/dima/case_study/tables"
SOLVE = f"{V}/solve"
NAV = (25, 20, 15, 10)
SUP = (20, 15, 10, 5, 2.5)
SPEEDS = (1.0, 1.5, 2.0, 2.5)
CAP = 0.91
DL = 2000.0
MODES = "EVGX"
WN = "/scratch2/dima/whisper_npu/tabs"
AP_FREE = json.load(open(f"{WN}/rt_npu3/plan.json"))["npu_asr"]["profile"]        # A78C free: mel / decode on the A78C x4
AP_FREE = dict(AP_FREE, mel_cpus=AP_FREE["cpus"], dec_cpus=AP_FREE["cpus"], mpc_b3_over_b4=1.0, margin_ms=0.0)
AP_MPC = json.load(open(f"{WN}/loco_npu3/info.json"))["profile"]                   # split MPC: mel / decode on A78C 3, MPC x3
B4, B3 = [0, 1, 2, 3], [0, 1, 2]
ORIG_BUILD = K._build
K.CHAIN_NODES = tuple(K.CHAIN_NODES) + ("wenc",)
K.COMP["wenc"], K.EN["wenc"] = "command", 0.0
K.COMP["asrc"], K.EN["asrc"] = "command", K.EN["asr"]
K.COMP["sup"] = "support net"
IDLE_W = 7.2                         # mk_tables.py host model (whole-board idle; the board run measures its own)


def up(rates, x):
    c = [r for r in rates if r >= x - 1e-9]
    return min(c) if c else max(rates)


def request(v, m):
    return ("R2", up(NAV, 12.5 * v), up(SUP, 10 * v) if m in "VX" else 0)


def ladder(req):
    return util_cap.vq_nav_ladder(req[0], req[1], req[2], rates=NAV, support_rates=SUP)


def cfg(m, e):
    return MS.name(m, *e)


# ---------------------------------------------------------------------------------------------- solves (cached)
def lb_over(c):
    """util_cap lower-bound screen of an as-written spec (run_xpurt_schedule does this before solving)"""
    O = f"{SOLVE}/{c}"
    side = f"{O}/sched.util_cap.json"
    if os.path.exists(side):
        return json.load(open(side))["status"] not in ("within_cap",)
    return None


def solve(c):
    """table path of configuration c, or None when it does not plan within the cap"""
    O = f"{SOLVE}/{c}"
    if os.path.exists(f"{O}/cpsat.table"):
        return f"{O}/cpsat.table"
    if os.path.exists(f"{O}/sched.util_cap.json") and json.load(open(f"{O}/sched.util_cap.json"))["status"] != "within_cap":
        return None
    if os.path.exists(f"{O}/NOSCHED"):
        return None
    MS.write(SOLVE, c)
    r = subprocess.run(["bash", f"{HERE}/solve_case.sh", c], capture_output=True, text=True)
    open(f"{SOLVE}/{c}.solve.out", "w").write(r.stdout + r.stderr)
    if os.path.exists(f"{O}/cpsat.table"):
        return f"{O}/cpsat.table"
    os.makedirs(O, exist_ok=True)
    open(f"{O}/NOSCHED", "w").write(r.stdout + r.stderr)
    return None


def walk(m, req, start=0):
    """first ladder entry (from index start) of mode m that plans: (index, entry, table) or None"""
    L = ladder(req)
    for i in range(start, len(L)):
        if solve(cfg(m, L[i])):
            return i, L[i], solve(cfg(m, L[i]))
    return None


# ---------------------------------------------------------------------------------------------- command composite
INFO = {}


def _build_forms(AP):
    def _b(frames, asr, parser, grounding, cap, F):
        nodes, ents, jobs, HE = K.PC.composite(frames)
        nid, first = len(ents), None
        INFO.clear()
        if asr:
            WMS = AP["wenc_ms"]
            mel = xt.Entry(id=nid, node="asr", inst=0, group=0, job=len(jobs), u0=0, u1=1, start=0.0, dur=AP["mel_ms"],
                           rem=AP["mel_ms"] + sum(WMS) + AP["dec_ms"], rel=0.0, dl=HE, root=True, cpus=list(AP["mel_cpus"]), preds=[])
            jobs[("asr", 0)] = len(jobs); nodes["asr"] = ("asr", "asr", HE, HE)
            ents.append(mel); nid += 1
            jobs[("wenc", 0)] = len(jobs); nodes["wenc"] = ("wenc", "wenc@H", HE, HE)
            wch, prev = [], mel.id
            for gi, ((u0, u1), ms) in enumerate(zip(AP["wenc_groups"], WMS)):
                wch.append(xt.Entry(id=nid, node="wenc", inst=0, group=gi, job=jobs[("wenc", 0)], u0=u0, u1=u1, start=0.0, dur=ms,
                                    rem=sum(WMS[gi:]), rel=0.0, dl=HE, root=False, cpus=[K.NPU], preds=[(prev, 0)]))
                prev = nid; nid += 1
            sim = K.insert_chain(ents, wch, F, cap)
            feas = sim is not None
            peak = 1.0
            if feas:
                byid = {e.id: e for e in ents + wch}
                wb = K._wbusy({i: v for i, v in sim.items() if i in byid}, byid, F)
                peak = max(wb.values()) / F if wb else 0.0
            con = any(e.node == "mpc" and set(e.cpus) & set(B4) and e.start < K.ASR_P50 for e in ents)
            f, why = asr_forms.choose(con, feas, peak, CAP)
            INFO["asr_form_choice"] = {"a78c_contended": con, "npu_feasible": feas, "npu_peak_with_encoder": round(peak, 4),
                                       "chosen": f, "reason": why}
            if f == "cpu":
                r = ORIG_BUILD(frames, asr, parser, grounding, cap, F)
                if r is not None:
                    r[0]["asr"] = ("asr", "asrc", r[3], r[3])
                return r
            ents.extend(wch)
            st = max(mel.start + mel.dur, sim[wch[-1].id][1])
            dec = xt.Entry(id=nid, node="asr", inst=0, group=1, job=jobs[("asr", 0)], u0=1, u1=2, start=st, dur=AP["dec_ms"],
                           rem=AP["dec_ms"], rel=0.0, dl=HE, root=False, cpus=list(AP["dec_cpus"]), preds=[(mel.id, 0), (wch[-1].id, 0)])
            ents.append(dec); nid += 1
            first = dec.id
            tend = dec.start + dec.dur + AP["margin_ms"]
            nb3 = 0
            if AP["mpc_b3_over_b4"] != 1.0:
                for e in ents:
                    if e.node == "mpc" and sorted(e.cpus) == B4 and e.start < tend:
                        e.cpus = list(B3); e.dur *= AP["mpc_b3_over_b4"]; e.rem *= AP["mpc_b3_over_b4"]; nb3 += 1
            INFO.update(asr_planned_end_ms=round(dec.start + dec.dur, 2), mpc_b3_entries=nb3)
        sim, chain = None, []
        if parser:
            chain = K._chain(nid, jobs, nodes, HE, first, grounding)
            sim = K.insert_chain(ents, chain, F, cap)
            if sim is None:
                return None
            ents.extend(chain)
        return nodes, ents, jobs, HE, sim, chain
    return _b


def a78c_overlap(table):
    """A78C over-commit of a written table: two entries sharing an A78C hart (0-3) overlap in planned time (a team entry
    occupies each of its harts; the split MPC on harts 0-2 beside the NPU-form decode on hart 3 does not overlap)"""
    T = xt.read_table(table)
    worst = 0.0
    for h in B4:
        iv = sorted((e["start"], e["start"] + e["dur"]) for e in T["ents"] if h in e["cpus"])
        end = -1e9
        for s_, e_ in iv:
            worst = max(worst, end - s_)
            end = max(end, e_)
    return round(max(0.0, worst), 3)


def within(info):
    U = info["metrics"]["util"]
    over = []
    if U.get("NPU", {}).get("frame_max", 0) > CAP + 1e-9:
        over.append("NPU")
    if info.get("a78c_overlap_ms", 0.0) > 0.5:
        over.append("A78C")
    if U.get("GPU", {}).get("frame_max", 0) > CAP + 1e-9:
        over.append("GPU")
    return not over, over


def command(c, out):
    """command composite on the frames of configuration c -> info (goal_ms, within, form) or None"""
    cache = out.replace(".table", ".info.json")
    if os.path.exists(cache) and os.path.exists(out):
        return json.load(open(cache))
    T = xt.read_table(solve(c))
    m = c.split("_")[0]
    K._build = _build_forms(AP_MPC if m in "GX" else AP_FREE)
    try:
        i = K.command_table(out, [], T, "clips", cap=CAP,
                            comment=f"case-tables command composite on {c} frames: ASR (planner form) -> parser -> grounding, cap {CAP}")
    finally:
        K._build = ORIG_BUILD
    if i is None:
        return None
    i.update(INFO)
    i["goal_ms"] = i["grounding_planned_end_ms"]
    i["a78c_overlap_ms"] = a78c_overlap(out)
    i["within"], i["over"] = within(i)
    i["base"] = c
    json.dump(i, open(cache, "w"), indent=1, default=str)
    return i


def walk_cmd(m, req, start, tabdir):
    """the +C ladder: from the mode's chosen entry down its ladder, the first composite within the cap and the deadline"""
    L = ladder(req)
    tried = []
    for k in range(start, len(L)):
        c = cfg(m, L[k])
        if not solve(c):
            tried.append({"cfg": c, "plans": False})
            continue
        i = command(c, f"{tabdir}/C_{c}.table")
        tried.append({"cfg": c, "plans": True, "goal_ms": i and i["goal_ms"], "within": i and i["within"], "over": i and i["over"],
                      "form": i and i["asr_form_choice"]["chosen"]})
        if i and i["within"] and i["goal_ms"] <= DL:
            return k, L[k], i, tried
    return None, None, None, tried


# ---------------------------------------------------------------------------------------------- metrics -> runner entries
def mode_metrics(c):
    T = xt.read_table(solve(c))
    mt = K.metrics(T, K.CAPWIN, base_ms=T["hyper_ms"])
    P, comp = K.table_power(T)
    return {"metrics": mt, "P_W": P, "P_comp": comp, "H_ms": T["hyper_ms"]}


def entry(m, c, mm, v_max=None, cmdinfo=None):
    _, r, f, s = MS.parse(c.replace("p", "."))
    R = (cmdinfo or mm)["metrics"]["resp"]
    U = (cmdinfo or mm)["metrics"]["util"]
    mpc = m in "GX"
    d = dict(nav_hz=f, nav_lat_ms=R.get("perception", {}).get("p50"), rung=r, yolo_lat_ms=2.9, sup_hz=(s if s != int(s) else int(s)),
             sup_lat_ms=R.get("sup", {}).get("p50", 0.0) if s else 0.0, stu_ms=R.get("stu", {}).get("p50"),
             mpc_ms=(R.get("mpc", {}).get("p50") if mpc else 10.28), mpc_form=("split" if mpc else "split"), mpc_outage_ms=0.0,
             U_npu=U.get("NPU", {}).get("mean"), U_npu_100ms_max=U.get("NPU", {}).get("frame_max"), within_cap=True,
             power_W=round(IDLE_W + (cmdinfo or mm)["P_W"], 3), table=c)
    if mpc and cmdinfo and cmdinfo.get("mpc_b3_entries"):
        d["mpc_form"] = "split (A78C x3 during the command)"
    if v_max is not None:
        d["v_max"] = v_max
    return d


def main():
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 3
    os.makedirs(SOLVE, exist_ok=True)
    plan = {"label": "PRELIMINARY: host-planned XPU-RT tables (case-tables); board-run p50s replace the planned values",
            "defaults": {"cap": CAP, "nav_rates": NAV, "support_rates": SUP, "default_rung": util_cap.VQ_DEFAULT_RUNG,
                         "command_deadline_ms": DL, "asr_forms": "asr_forms.choose (whisper-npu)",
                         "walker": "deferral + events never shed (Q576 defaults on --platform vq)"},
            "pro": {}, "static": {}, "slow": {}, "sets": {}}
    # 1. per-mode ladder walks (pro / rea), all speeds in parallel
    reqs = {(v, m): request(v, m) for v in SPEEDS for m in MODES}
    with CF.ThreadPoolExecutor(jobs) as ex:
        res = dict(zip(reqs, ex.map(lambda k: walk(k[1], reqs[k]), reqs)))
    for (v, m), r in res.items():
        plan["pro"].setdefault(str(v), {})[m] = {"request": reqs[(v, m)], "index": r and r[0], "chosen": r and r[1],
                                                 "cfg": r and cfg(m, r[1])}
        print("mode", v, m, reqs[(v, m)], "->", r and r[1], flush=True)
    # 2. +C ladders (pro / rea): sequential (composites patch module state)
    for v in SPEEDS:
        d = f"{V}/tabs/cmd"
        os.makedirs(d, exist_ok=True)
        for m in MODES:
            P = plan["pro"][str(v)][m]
            if P["index"] is None:
                P["C"] = None
                continue
            k, e, i, tried = walk_cmd(m, reqs[(v, m)], P["index"], d)
            P["C"] = {"index": k, "chosen": e, "cfg": e and cfg(m, e), "goal_ms": i and i["goal_ms"], "form": i and i["asr_form_choice"],
                      "tried": tried}
            print("cmd", v, m, "->", e, i and i["goal_ms"], i and i["asr_form_choice"]["chosen"], flush=True)
    # 3. static: the X+C entry everywhere (support on everywhere)
    for v in SPEEDS:
        w = plan["pro"][str(v)]["X"]["C"]["chosen"]
        S = {}
        for m, base in (("E", "V"), ("V", "V"), ("G", "X"), ("X", "X")):
            c = cfg(base, w)
            ok = solve(c)
            i = command(c, f"{V}/tabs/cmd/C_{c}.table") if ok else None
            S[m] = {"cfg": c, "plans": bool(ok), "C_goal_ms": i and i["goal_ms"], "C_within": i and i["within"]}
        plan["static"][str(v)] = {"entry": w, "modes": S}
        print("static", v, w, {m: (s["cfg"], s["C_goal_ms"], s["C_within"]) for m, s in S.items()}, flush=True)
    # 4. slow: highest v' per mode whose request plans (and + C composite fits)
    for v in SPEEDS:
        S = {}
        for m in MODES:
            for c_ in ("", "C"):
                vm = v
                while vm > 0.25:
                    e = request(vm, m)
                    c = cfg(m, e)
                    if solve(c):
                        if not c_:
                            break
                        i = command(c, f"{V}/tabs/cmd/C_{c}.table")
                        if i and i["within"] and i["goal_ms"] <= DL:
                            break
                    vm = round(vm - 0.05, 2)
                S[m + c_] = {"v_max": vm, "request": request(vm, m), "cfg": cfg(m, request(vm, m))}
        plan["slow"][str(v)] = S
        print("slow", v, {k: (s["v_max"], s["cfg"]) for k, s in S.items()}, flush=True)
    json.dump(plan, open(f"{V}/plan.json", "w"), indent=1, default=str)
    write_sched(plan)


def write_sched(plan):
    """runner schedule JSONs (isaac_hybrid --sched) from the PLAN (board p50s replace these after the runs: fold_board.py)"""
    out = f"{V}/sched_planned"
    os.makedirs(out, exist_ok=True)
    MM = {}

    def mm(c):
        if c not in MM:
            MM[c] = mode_metrics(c)
        return MM[c]
    for v in SPEEDS:
        sv = str(v)
        arms = {}
        # pro / rea
        modes, cl, lad = {}, {}, {}
        for m in MODES:
            P = plan["pro"][sv][m]
            modes[m] = entry(m, P["cfg"], mm(P["cfg"]))
            ci = command(P["C"]["cfg"], f"{V}/tabs/cmd/C_{P['C']['cfg']}.table")
            modes[m + "C"] = entry(m, P["C"]["cfg"], mm(P["C"]["cfg"]), cmdinfo=ci)
            cl[m] = cl[m + "C"] = ci["goal_ms"]
            lad[m] = {"request": P["request"], "chosen": P["chosen"]}
            lad[m + "C"] = {"request": P["request"], "chosen": P["C"]["chosen"], "asr_form": P["C"]["form"]}
        for nm, sw, arb in (("pro", "pro", "proactive_ps"), ("rea", "rea", "reactive_ps")):
            arms[nm] = dict(modes=modes, cmd_lat_ms=cl, switching=sw, sup_switch=sw, arb=arb, ladder=lad,
                            note=f"XPU-RT tables per mode (cap {CAP}, vq_nav_ladder, +C within the cap and {DL:g} ms), "
                                 f"{'proactive' if sw == 'pro' else 'reactive'} switching")
        # static
        S = plan["static"][sv]
        modes, cl = {}, {}
        for m in MODES:
            c = S["modes"][m]["cfg"]
            ci = command(c, f"{V}/tabs/cmd/C_{c}.table")
            modes[m] = entry(m, c, mm(c))
            modes[m + "C"] = entry(m, c, mm(c), cmdinfo=ci)
            cl[m] = cl[m + "C"] = ci["goal_ms"]
        arms["static"] = dict(modes=modes, cmd_lat_ms=cl, switching="none", sup_switch="always", arb="proactive_ps",
                              note=f"one table everywhere: the X+C entry {S['entry']}, support net always on")
        # slow
        S = plan["slow"][sv]
        modes, cl = {}, {}
        for m in MODES:
            c = S[m]["cfg"]
            modes[m] = entry(m, c, mm(c), v_max=S[m]["v_max"])
            c2 = S[m + "C"]["cfg"]
            ci = command(c2, f"{V}/tabs/cmd/C_{c2}.table")
            modes[m + "C"] = entry(m, c2, mm(c2), v_max=S[m + "C"]["v_max"], cmdinfo=ci)
            cl[m] = cl[m + "C"] = ci["goal_ms"]
        arms["slow"] = dict(modes=modes, cmd_lat_ms=cl, switching="pro", sup_switch="pro", arb="proactive_ps",
                            note="request kept; v_max per mode = the highest speed whose request plans within the cap (+C: and the deadline)")
        for nm, T in arms.items():
            T = dict(name=f"{nm}_v{v}", design_speed=v, cap=CAP, src="XPU-RT plan (case-tables gen_plan_case.py); PLANNED until board-run", **T)
            json.dump(T, open(f"{out}/{nm}_v{v}.json", "w"), indent=1, default=str)
    print("wrote", out)


if __name__ == "__main__":
    main()
