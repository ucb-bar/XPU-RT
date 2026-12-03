#!/usr/bin/env python3
"""vq-power-budget (2026-12-02): mode tables and mode sequences of the vq-rt-gantt scenario under board power budgets,
static vs terrain-aware.

Budget kind: PER-MODE PEAK. Every table the run uses (E easy trail, V vegetation, G gap, C voice command) must have a
modelled mean power above idle over its own period (100 ms - 1 s for E / V / G; the whole command window for C) at or
below the budget B (W above idle, xpu-rt/power_budget.py; the walker measures idle before every run).
  terrain-aware: each mode its own highest-fidelity plan within B: E / V / G = run_xpurt_schedule.py --power-budget B
                 (the mode's fidelity ladder, mk_solve.py); C = of the frame choices (ASR-time / parser-time frames R2 / R5,
                 R2 / R2, R3 / R5, R3 / R3, R5 / R5, R5 5 Hz / R5 5 Hz), each with its smallest parser stretch (0 / 100 / 200
                 / 400 / 800 ms, composite.py) within B, the one with the earliest planned goal.
  static:        one fidelity for the whole run: the first global level L0..L7 (rung, navigation rate, support rate,
                 MPC form) whose instance in EVERY mode is within B; C keeps that level's frames throughout and takes
                 the smallest stretch within B.
Unbudgeted: the as-written plans (= vq-rt-gantt's proactive arm: C with R2 frames during the ASR, R5 during the parser).
Timeline (vq-rt-gantt proactive arm): E 0-2.5 s, V 2.5-6.0 (0.5 s look-ahead before the vegetation at 3.0), E 6.0-7.0,
G 7.0-10.5, E 10.5-12.7, C from the end-of-utterance detection at 12.7 s, E to 17.0 s; switch times rounded to the nearest
table boundary.
  gen_scenario.py BUDGET[,BUDGET...]   -> /scratch2/dima/power_budget/tabs/<arm>_<B>/, results/scenario_plan.json"""
import json, math, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import xw_table as xt  # noqa: E402
import composite as C  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))), "xpu-rt"))
import power_budget as pb  # noqa: E402
GUARD = float(os.environ.get("PB_GUARD", pb.DEFAULT_GUARD_W))   # Q574: plans fit budget - guard
SFX = os.environ.get("PB_SUFFIX", "")                            # output name suffix (keeps earlier scenario sets)

W = "/scratch2/dima/power_budget"
FIT = json.load(open(f"{W}/results/power_model_fit.json"))
TH = FIT["theta"]
EN = dict(FIT["measured_energy_mJ"])
EN.update({"vipl": TH["E_vipl"], "mpcS": TH["E_mpcS"], "mpcG": TH["E_mpcG"], "asr": TH["E_asr"], "q0": TH["E_q0"],
           "qh": TH["E_q0"] * FIT["qh_over_q0"], "map": 0.0, "vad": 0.0})
# Q574 follow-up (2026-12-03): command-event refit from single events (results/power_model_cmd_refit.json): ASR energy and an
# NPU wake-up energy per gated (stretched) parser call
CMD = f"{W}/results/power_model_cmd_refit.json"
if os.path.exists(CMD):
    _c = json.load(open(CMD))
    EN["asr"] = _c["E_asr"]
    EN["wake"] = _c["E_wake_gated_call"]
else:
    EN["wake"] = 0.0
KEY = {"v4m3@S": "mpcS", "v4m3@G": "mpcG", "q0@H": "q0", "qh@H": "qh", "clips@H": "clips"}
NPU_KEYS = {"stu", "da2", "da2m", "da2s", "clip", "clips", "sup", "supb", "vipl", "q0", "qh"}
COMP = {"stu": "student", "da2": "perception", "da2m": "perception", "da2s": "perception", "clips": "perception",
        "vipl": "perception", "sup": "support net", "mpcS": "MPC", "mpcG": "MPC", "asr": "command", "q0": "command",
        "qh": "command", "map": "services", "vad": "services"}


def table_power(path):
    """modelled W above idle of a walker table (the fitted model: energies x jobs / period + NPU static + A55 services);
    the command's grounding pass counts as command"""
    T = xt.read_table(path)
    seen, comp, P = set(), {}, 0.0
    npu = svc = False
    for e in T["ents"]:
        n = T["nodes"][e["node"]]
        k = (e["node"], e["inst"])
        if k in seen:
            continue
        seen.add(k)
        key = KEY.get(n["model"], n["model"].split("@")[0])
        w = EN[key] / T["hyper_ms"]
        c = "command" if n["name"] == "gnd" else COMP[key]
        comp[c] = comp.get(c, 0.0) + w
        npu |= key in NPU_KEYS
        svc |= key in ("map", "vad")
    gated = sum(1 for e in T["ents"] if T["nodes"][e["node"]]["name"] == "q" and e["root"])
    if gated:
        comp["command"] = comp.get("command", 0.0) + gated * EN["wake"] / T["hyper_ms"]
    if npu:
        comp["NPU static"] = TH["S_htp"]
    if svc:
        comp["services"] = comp.get("services", 0.0) + TH["P_svc"]
    return round(sum(comp.values()), 4), {k: round(v, 4) for k, v in comp.items()}, T["hyper_ms"]


STEPS = {"E": ["E_w", "E_s0", "E_s1", "E_s2"], "V": ["V_w"] + [f"V_s{i}" for i in range(6)], "G": ["G_w"] + [f"G_s{i}" for i in range(4)]}
# global static levels: (name, E table, V table, G table, rung, nav Hz, support Hz, MPC form)
LEVELS = [("L0 R2 10 Hz, support 10 Hz, MPC split", "E_w", "V_w", "G_w", "R2", 10, 10, "split"),
          ("L1 support 5 Hz", "E_w", "V_s0", "G_w", "R2", 10, 5, "split"),
          ("L2 support 2 Hz", "E_w", "V_s1", "G_w", "R2", 10, 2, "split"),
          ("L3 + MPC GPU", "E_w", "V_s1", "G_s0", "R2", 10, 2, "GPU"),
          ("L4 + R3", "E_s0", "V_s2", "G_s1", "R3", 10, 2, "GPU"),
          ("L5 + R5", "E_s1", "V_s3", "G_s2", "R5", 10, 2, "GPU"),
          ("L6 + 5 Hz navigation", "E_s2", "V_s4", "G_s3", "R5", 5, 2, "GPU"),
          ("L7 no support", "E_s2", "V_s5", "G_s3", "R5", 5, 0, "GPU")]
FID = {  # table -> (rung, nav Hz, support Hz, MPC form)
    "E_w": ("R2", 10, None, None), "E_s0": ("R3", 10, None, None), "E_s1": ("R5", 10, None, None), "E_s2": ("R5", 5, None, None),
    "V_w": ("R2", 10, 10, None), "V_s0": ("R2", 10, 5, None), "V_s1": ("R2", 10, 2, None), "V_s2": ("R3", 10, 2, None),
    "V_s3": ("R5", 10, 2, None), "V_s4": ("R5", 5, 2, None), "V_s5": ("R5", 5, 0, None),
    "G_w": ("R2", 10, None, "split"), "G_s0": ("R2", 10, None, "GPU"), "G_s1": ("R3", 10, None, "GPU"),
    "G_s2": ("R5", 10, None, "GPU"), "G_s3": ("R5", 5, None, "GPU")}
STRETCH = [0.0, 100.0, 200.0, 400.0, 800.0]
TBL = lambda name: f"{W}/solve/{name}/cpsat.table"


def command(out, asr_tab, parse_tab, stretch):
    fa = xt.read_table(TBL(asr_tab))
    n_asr = int(C.ASR_P50 // fa["hyper_ms"])          # frames fully inside the planned ASR keep the ASR-time fidelity
    info = C.command_table(out, [fa] * n_asr, xt.read_table(TBL(parse_tab)), stretch=stretch,
                           comment=f"vq-power-budget command: ASR frames {asr_tab}, parser frames {parse_tab}, stretch {stretch} ms")
    if info is None:
        return None
    P, comp, H = table_power(out)
    info.update(P_W=P, comp=comp, asr_frames=asr_tab, parse_frames=parse_tab)
    return info


def solve_terrain(M, B):
    tag = f"{M}_b{B:g}{SFX}"
    r = subprocess.run(["bash", f"{HERE}/solve.sh", M, tag, f"{B:g}"], capture_output=True, text=True,
                       env=dict(os.environ, PB_GUARD_ARG=f"{GUARD:g}"))
    side = f"{W}/solve/{tag}/sched.util_cap.json"
    if r.returncode != 0 or not os.path.exists(f"{W}/solve/{tag}/cpsat.table"):
        return None, r.stdout[-800:]
    rec = json.load(open(side))
    return tag, rec


def seq(tabs):
    """mode sequence over the 17 s timeline: tabs = {E, V, G, C} table paths (indices 0..3)"""
    H = {k: xt.read_table(v)["hyper_ms"] / 1e3 for k, v in tabs.items()}
    plan = [("E", 2.5), ("V", 6.0), ("E", 7.0), ("G", 10.5), ("E", 12.7), ("C", None), ("E", 17.0)]
    idx = {"E": 0, "V": 1, "G": 2, "C": 3}
    t, out, phases = 0.0, [], []
    for m, end in plan:
        if m == "C":
            n = 1
        else:
            n = max(1, int(round((end - t) / H[m])))
        out.append(f"{idx[m]}:{n}")
        phases.append((m, round(t, 3), round(t + n * H[m], 3)))
        t += n * H[m]
    return ",".join(out), sum(int(x.split(":")[1]) for x in out), phases


def main():
    budgets = [float(b) for b in sys.argv[1].split(",")]
    plan = {"model": FIT["theta"], "budget_kind": "per-mode peak: each table's modelled mean power above idle over its own period",
            "arms": {}}
    allp = {name: table_power(TBL(name)) for st in STEPS.values() for name in st}
    plan["step_power"] = {k: {"P_W": v[0], "comp": v[1], "H_ms": v[2], "fid": FID[k]} for k, v in allp.items()}
    # unbudgeted: as written
    d = f"{W}/tabs/asw"
    os.makedirs(d, exist_ok=True)
    cinfo = command(f"{d}/C.table", "E_w", "E_s1", 0.0)
    for k, v in {"E": "E_w", "V": "V_w", "G": "G_w"}.items():
        os.system(f"cp {TBL(v)} {d}/{k}.table")
    tabs = {k: f"{d}/{k}.table" for k in "EVG"}; tabs["C"] = f"{d}/C.table"
    s, n, ph = seq(tabs)
    plan["arms"]["asw"] = {"budget": None, "tables": {"E": "E_w", "V": "V_w", "G": "G_w"}, "C": cinfo, "seq": s, "epochs": n,
                           "phases": ph, "P_W": {m: table_power(tabs[m])[0] for m in "EVGC"}}
    for B in budgets:
        # terrain-aware: the scheduler's ladder per mode
        tsel, recs = {}, {}
        for M in "EVG":
            tag, rec = solve_terrain(M, B)
            if tag is None:
                tsel[M] = None; recs[M] = rec
                continue
            deg = rec.get("degradation") or {}
            name = "as written" if rec["status"] == "within_cap" else deg.get("name")
            st = STEPS[M][0] if name == "as written" else STEPS[M][1 + [x["name"] for x in json.load(open(f"{W}/solve/wl_{M}.json"))["scheduler"]["fidelity_ladder"]].index(name)]
            tsel[M] = st
            recs[M] = {"step": name, "table": st, "tag": tag, "guard_W": rec["power_budget"].get("guard_W"), "solver_P_W": rec["power_budget"]["power"]["P_W"], "table_P_W": allp[st][0]}
        # C: of the candidates within B, the earliest planned goal (command latency); ties go to the higher fidelity
        d = f"{W}/tabs/ter_b{B:g}{SFX}"
        os.makedirs(d, exist_ok=True)
        cands = []
        lim = B - GUARD
        for fi, (asr_t, par_t) in enumerate((("E_w", "E_s1"), ("E_w", "E_w"), ("E_s0", "E_s1"), ("E_s0", "E_s0"),
                                             ("E_s1", "E_s1"), ("E_s2", "E_s2"))):
            for g in STRETCH:
                info = command(f"{d}/C_try.table", asr_t, par_t, g)
                if info and info["P_W"] <= lim + 1e-9:
                    cands.append((info["grounding_planned_end_ms"], fi, g, asr_t, par_t))
                    break
        c = None
        if cands:
            _, fi, g, asr_t, par_t = min(cands)
            c = command(f"{d}/C.table", asr_t, par_t, g)
        if os.path.exists(f"{d}/C_try.table"):
            os.remove(f"{d}/C_try.table")
        arm = {"budget": B, "guard": GUARD, "tables": tsel, "solver": recs, "C": c}
        if all(tsel.values()) and c:
            for M in "EVG":
                os.system(f"cp {W}/solve/{recs[M]['tag']}/cpsat.table {d}/{M}.table")
            tabs = {k: f"{d}/{k}.table" for k in "EVGC"}
            arm["seq"], arm["epochs"], arm["phases"] = seq(tabs)
            arm["P_W"] = {m: table_power(tabs[m])[0] for m in "EVGC"}
        plan["arms"][f"ter_b{B:g}{SFX}"] = arm
        # static: the first global level whose every mode instance fits
        sarm = {"budget": B, "guard": GUARD, "level": None}
        for L in LEVELS:
            name, e, v, g_, rung, nav, sup, mpc = L
            if any(allp[t][0] > B - GUARD + 1e-9 for t in (e, v, g_)):
                continue
            d = f"{W}/tabs/sta_b{B:g}{SFX}"
            os.makedirs(d, exist_ok=True)
            cs = None
            for st in STRETCH:
                info = command(f"{d}/C.table", e, e, st)
                if info and info["P_W"] <= B - GUARD + 1e-9:
                    cs = info
                    break
            if cs is None:
                continue
            for M, t in zip("EVG", (e, v, g_)):
                os.system(f"cp {TBL(t)} {d}/{M}.table")
            tabs = {k: f"{d}/{k}.table" for k in "EVGC"}
            sarm.update(level=name, tables={"E": e, "V": v, "G": g_}, C=cs)
            sarm["seq"], sarm["epochs"], sarm["phases"] = seq(tabs)
            sarm["P_W"] = {m: table_power(tabs[m])[0] for m in "EVGC"}
            break
        plan["arms"][f"sta_b{B:g}{SFX}"] = sarm
    plan["guard_W"] = GUARD
    json.dump(plan, open(f"{W}/results/scenario_plan{SFX}.json", "w"), indent=1)
    for k, a in plan["arms"].items():
        print(k, a.get("level", ""), a.get("tables"), "C", (a.get("C") or {}).get("asr_frames"), (a.get("C") or {}).get("parse_frames"),
              (a.get("C") or {}).get("stretch_ms"), (a.get("C") or {}).get("grounding_planned_end_ms"), "P", a.get("P_W"), a.get("seq"))


if __name__ == "__main__":
    main()
