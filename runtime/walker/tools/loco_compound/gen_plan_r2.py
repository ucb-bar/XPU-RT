#!/usr/bin/env python3
"""loco-compound R2-15 variant (phase 3, 2026-12-03, PRELIMINARY; Q577: R2 at 15 Hz is the top navigation rung near people):
as gen_plan.py on the solve_r2 tables (200 ms plans), outputs tabs_r2/, results/plan_r2.json. Original doc:

loco-compound (2026-12-02, PRELIMINARY): the arms of the compound scenario, their walker tables and mode sequences, the
planned per-mode metrics and modelled power, and the per-arm per-mode timing parameters for the Isaac closed loop.

World timeline (s): E 0-3, V 3-9 (tall grass, support net), X 9-25 (grass + loose rubble + people: V and the gap/MPC mode
G at once), end-of-utterance detection 12.0 (command composite C on X frames), E 25-30.
Switching (vq-rt-gantt Q568): proactive = 0.5 s map look-ahead on entry, switch at exit, prewarm 3 ms, latch 6 ms, the
voice chain as ONE table from the EOU detection; reactive = switch one frame after arrival / exit, no prewarm, latch 2 ms,
an ASR table from the EOU detection (ceil(ASR p90 549.9 ms / 100 ms) = 6 frames) then a separate parse table.
Arms:
  a   full fidelity, cap OFF: R0 10 Hz, support DINOv2-S 10 Hz, MPC split 50 Hz, student 50 Hz; the command chain inserted
      immediately (vq-rt-gantt insertion: deadlines only), split MPC kept beside the synchronous ASR.
  b   cap 0.91, terrain-aware: each mode its first within-cap ladder step (solve.sh with the cap on); X+C walks the command
      ladder (COMMAND_LADDER below) and takes the first within-cap alternative.
  c   static: the first global level (LEVELS) whose X+C instance is within the cap, used in every mode.
  b_dl / c_dl   as b / c with a command deadline DL_MS (end-of-utterance detection -> goal) added to the X+C acceptance.
  gen_plan.py [DL_MS]  -> /scratch2/dima/loco_compound/board/{tabs/<arm>_<pro|rea>/, results/plan.json, results/params.json}"""
import json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compound as K  # noqa: E402
import xw_table as xt  # noqa: E402

W = K.W
DL = float(sys.argv[1]) if len(sys.argv) > 1 else 2000.0
CAP = 0.91
TBL = lambda n: f"{W}/solve_r2/{n}/cpsat.table"
RT = lambda n: xt.read_table(TBL(n))
N_ASR = 6                                   # ASR window: ceil(ASR p90 / 100 ms) x 100 ms = 600 ms
# table -> (rung, nav Hz, support Hz, MPC form)
FID = {"rE_w": ("R2", 15, 0, None), "rE_s0": ("R3", 15, 0, None), "rE_s1": ("R5", 15, 0, None), "rE_s2": ("R5", 10, 0, None),
       "rE_s3": ("R5", 5, 0, None),
       "rV_w": ("R2", 15, 10, None), "rV_s0": ("R2", 15, 5, None), "rV_s1": ("R2", 15, 2, None), "rV_s2": ("R3", 15, 2, None),
       "rV_s3": ("R5", 15, 2, None), "rV_s4": ("R5", 10, 2, None), "rV_s5": ("R5", 5, 2, None), "rV_s6": ("R5", 5, 0, None),
       "rX_w": ("R2", 15, 10, "split"), "rX_s0": ("R2", 15, 10, "GPU"), "rX_s1": ("R2", 15, 5, "GPU"), "rX_s2": ("R2", 15, 2, "GPU"),
       "rX_s3": ("R3", 15, 2, "GPU"), "rX_s4": ("R5", 15, 2, "GPU"), "rX_s5": ("R5", 10, 2, "GPU"), "rX_s6": ("R5", 5, 2, "GPU"),
       "rX_s7": ("R5", 5, 0, "GPU")}
STEPNAME = {}
for M in "EVX":
    lad = json.load(open(f"{W}/solve_r2/wl_{M}.json"))["scheduler"]["fidelity_ladder"]
    STEPNAME[f"r{M}_w"] = "as written"
    for i, s in enumerate(lad):
        STEPNAME[f"r{M}_s{i}"] = s["name"]
# global static levels: (name, E, V, X)
LEVELS = [("L0 R2 15 Hz, support 10 Hz, MPC split", "rE_w", "rV_w", "rX_w"),
          ("L1 MPC GPU", "rE_w", "rV_w", "rX_s0"),
          ("L2 + support 5 Hz", "rE_w", "rV_s0", "rX_s1"),
          ("L3 + support 2 Hz", "rE_w", "rV_s1", "rX_s2"),
          ("L4 + R3", "rE_s0", "rV_s2", "rX_s3"),
          ("L5 + R5", "rE_s1", "rV_s3", "rX_s4"),
          ("L6 + 10 Hz navigation", "rE_s2", "rV_s4", "rX_s5"),
          ("L7 + 5 Hz navigation", "rE_s3", "rV_s5", "rX_s6"),
          ("L8 no support", "rE_s3", "rV_s6", "rX_s7")]
# X+C command ladder: (name, ASR-frame table, parse-frame table, chain insertion cap); alternatives in order, the first
# within the cap on every machine (NPU per 100 ms window <= 0.91; A78C: no split MPC beside the ASR) [and the deadline] wins
COMMAND_LADDER = [("as written: X frames, chain immediate", "rX_w", "rX_w", None),
                  ("MPC GPU while the ASR runs, chain immediate", "rX_s0", "rX_w", None),
                  ("MPC GPU while the ASR runs, parser held to the cap", "rX_s0", "rX_w", CAP)] + \
                 [(f"X step '{STEPNAME[f'rX_s{k}']}', parser held to the cap", f"rX_s{k}", f"rX_s{k}", CAP) for k in range(8)]


def gnd(t):
    return "clips"                              # R2 and below ground with one CLIPSeg@160 pass


def mode_info(name):
    T = RT(name)
    m = K.metrics(T, K.CAPWIN, base_ms=T["hyper_ms"])
    P, comp = K.table_power(T)
    side = f"{W}/solve_r2/{name}/sched.util_cap.json"
    cap = json.load(open(side)) if os.path.exists(side) else None
    return {"table": name, "H_ms": T["hyper_ms"], "fid": FID[name], "step": STEPNAME.get(name), "metrics": m, "P_W": P,
            "P_comp": comp, "cap_status": cap and cap["status"], "solver_util": cap and cap["util"]}


def within(info):
    """(within, [over machines]): NPU per 100 ms window <= cap; A78C team not over-committed (split MPC beside the
    synchronous ASR: frame busy > 1); GPU per window <= cap"""
    U = info["metrics"]["util"]
    over = []
    if U.get("NPU", {}).get("frame_max", 0) > CAP + 1e-9:
        over.append("NPU")
    if U.get("A78C", {}).get("frame_max", 0) > 1.0 + 1e-9:
        over.append("A78C")
    if U.get("GPU", {}).get("frame_max", 0) > CAP + 1e-9:
        over.append("GPU")
    return not over, over


def command(out, asr_t, parse_t, cap, rea=False):
    fa = [RT(asr_t)] * (N_ASR if RT(asr_t)["hyper_ms"] == 100.0 else max(1, -(-N_ASR * 100 // int(RT(asr_t)["hyper_ms"]))))
    fp = RT(parse_t)
    if asr_t == parse_t and fp["hyper_ms"] != 100.0:
        fa = []
    if not rea:
        i = K.command_table(out, fa, fp, gnd(parse_t), cap=cap,
                            comment=f"loco-compound command (proactive, one table): ASR frames {asr_t}, parse frames {parse_t}, cap {cap}")
        if i is None:
            return None
        i["goal_ms"] = i["grounding_planned_end_ms"]
        i["within"], i["over"] = within(i)
        if FID[asr_t][3] == "split":
            i["mpc_outage"] = K.mpc_outage(RT(asr_t))
        return i
    if RT(asr_t)["hyper_ms"] > 200.0:         # reactive ASR table: 200 ms frames (rX_s0: full NPU fidelity, MPC GPU) x 3
        asr_t = "rX_s0"
    fa = [RT(asr_t)] * int(-(-N_ASR * 100 // int(RT(asr_t)["hyper_ms"])))
    a = K.command_table(out.replace(".table", "_asr.table"), fa, None, gnd(parse_t), cap=cap, parser=False,
                        comment=f"loco-compound reactive ASR table: {asr_t} frames + ASR")
    p = K.command_table(out.replace(".table", "_parse.table"), [], fp, gnd(parse_t), cap=cap, asr=False,
                        comment=f"loco-compound reactive parse table: {parse_t} frames + parser + grounding, cap {cap}")
    if a is None or p is None:
        return None
    HA = a["H_ms"]
    r = {"asr_table": a, "parse_table": p, "asr_frames_used": asr_t, "asr_table_ms": HA, "goal_ms": round(HA + p["grounding_planned_end_ms"], 2),
         "parser_planned_start_ms": round(HA + p["parser_planned_start_ms"], 2)}
    oa, ob = within(a), within(p)
    r["within"], r["over"] = oa[0] and ob[0], sorted(set(oa[1]) | set(ob[1]))
    if FID[asr_t][3] == "split":
        r["mpc_outage"] = K.mpc_outage(RT(asr_t))
    return r


def seq(arm, tabs, rea):
    """walker mode sequence (table index:count) and phases over the 30 s world timeline. tabs: {E, V, X, C} (C: list of
    command table names in order)"""
    H = {k: RT(v)["hyper_ms"] / 1e3 for k, v in tabs.items() if k in "EVX"}
    names = [tabs["E"], tabs["V"], tabs["X"]]
    cidx = []
    for c in tabs["Ctabs"]:
        names.append(c)
        cidx.append(len(names) - 1)
    if not rea:
        plan = [("E", 2.5), ("V", 8.5), ("X", 12.0), ("C", None), ("X", 25.0), ("E", 30.0)]
    else:
        plan = [("E", 3.0 + H["E"]), ("V", 9.0 + H["V"]), ("X", 12.0), ("C", None), ("X", 25.0 + H["X"]), ("E", 30.0)]
    idx = {"E": 0, "V": 1, "X": 2}
    t, out, ph = 0.0, [], []
    for m, end in plan:
        if m == "C":
            for k, c in zip(cidx, tabs["Ctabs"]):
                h = xt.read_table(c)["hyper_ms"] / 1e3
                out.append(f"{k}:1")
                ph.append(("C" if len(cidx) == 1 else ("C_asr" if c.endswith("_asr.table") else "C_parse"), round(t, 3), round(t + h, 3), os.path.basename(c)))
                t += h
            continue
        n = max(1, int(round((end - t) / H[m])))
        out.append(f"{idx[m]}:{n}")
        ph.append((m, round(t, 3), round(t + n * H[m], 3), tabs[m]))
        t += n * H[m]
    return ",".join(out), sum(int(x.split(":")[1]) for x in out), ph


def main():
    plan = {"label": "PRELIMINARY (host-planned, no board run yet)", "cap": CAP, "command_deadline_ms_for_dl_arms": DL,
            "modes": {}, "command_ladder": [], "step_latency": [], "arms": {}}
    for n in FID:
        plan["modes"][n] = mode_info(n)
    os.makedirs(f"{W}/tabs_r2/ladder", exist_ok=True)
    for name, at, pt, cap in COMMAND_LADDER:
        i = command(f"{W}/tabs_r2/ladder/C_{at}_{pt}_{cap}.table", at, pt, cap)
        plan["command_ladder"].append({"name": name, "asr_frames": at, "parse_frames": pt, "cap": cap,
                                       "goal_ms": i and i["goal_ms"], "within": i and i["within"], "over": i and i["over"],
                                       "util": i and i["metrics"]["util"], "resp": i and i["metrics"]["resp"],
                                       "P_W": i and i["P_W"], "mpc_outage": i and i.get("mpc_outage")})
    lad = plan["command_ladder"]
    first = next(k for k, s in enumerate(lad) if s["within"])
    first_dl = next((k for k, s in enumerate(lad) if s["within"] and s["goal_ms"] <= DL), None)

    def arm(key, E, V, X, cmd, cap, note, cmd_rea=None):
        for rea in (False, True):
            d = f"{W}/tabs_r2/{key}_{'rea' if rea else 'pro'}"
            os.makedirs(d, exist_ok=True)
            _, at, pt, ccap = cmd_rea if (rea and cmd_rea) else cmd
            ci = command(f"{d}/C.table", at, pt, ccap, rea=rea)
            for m, t in (("E", E), ("V", V), ("X", X)):
                shutil.copy(TBL(t), f"{d}/{m}.table")
            ctabs = [f"{d}/C.table"] if not rea else [f"{d}/C_asr.table", f"{d}/C_parse.table"]
            s, n, ph = seq(key, {"E": E, "V": V, "X": X, "Ctabs": ctabs}, rea)
            tabs = [f"{d}/E.table", f"{d}/V.table", f"{d}/X.table"] + ctabs
            with open(f"{d}/list.txt", "w") as f:
                f.write(" ".join(tabs) + "\n")
            plan["arms"][f"{key}_{'rea' if rea else 'pro'}"] = {"note": note, "tables": {"E": E, "V": V, "X": X}, "command": (cmd_rea if (rea and cmd_rea) else cmd)[0],
                                                                 "C": ci, "seq": s, "epochs": n, "phases": ph, "dir": d}

    arm("a", "rE_w", "rV_w", "rX_w", ("as written: X frames, chain immediate", "rX_w", "rX_w", None), None,
        "full fidelity, cap off (reference)")
    b_modes = {}
    for M in "EVX":
        b_modes[M] = f"r{M}_w" if plan["modes"][f"r{M}_w"]["cap_status"] == "within_cap" else None
    assert all(b_modes.values()), b_modes        # every mode's as-written plan is within the cap (else: first within-cap step)
    arm("b", b_modes["E"], b_modes["V"], b_modes["X"], COMMAND_LADDER[first], CAP,
        f"terrain-aware, cap {CAP}: X+C ladder step {first} '{COMMAND_LADDER[first][0]}'")
    st = None
    for L in LEVELS:                           # static: first level whose X+C instance is within the cap
        x = L[3]
        i = next((s for s in lad if s["asr_frames"] == ("rX_s0" if x == "rX_w" else x) and s["parse_frames"] == x and s["cap"] == CAP), None)
        if x == "rX_w":
            continue                             # split MPC is never within the cap beside the synchronous ASR
        if i and i["within"]:
            st = (L, i)
            break
    L, i = st
    arm("c", L[1], L[2], L[3], next(c for c in COMMAND_LADDER if c[1] == L[3] and c[2] == L[3] and c[3] == CAP), CAP,
        f"static level '{L[0]}' (first within the cap in X+C), every mode")
    # reactive: the same ladder, walked with the reactive command latency (ASR table + parse table)
    os.makedirs(f"{W}/tabs_r2/ladder_rea", exist_ok=True)
    plan["command_ladder_rea"] = []
    for name, at, pt, cap in COMMAND_LADDER:
        i = command(f"{W}/tabs_r2/ladder_rea/C_{at}_{pt}_{cap}.table", at, pt, cap, rea=True)
        plan["command_ladder_rea"].append({"name": name, "goal_ms": i and i["goal_ms"], "within": i and i["within"],
                                           "over": i and i["over"], "asr_table_ms": i and i["asr_table_ms"]})
    lr = plan["command_ladder_rea"]
    first_dl_rea = next((k for k, s in enumerate(lr) if s["within"] and s["goal_ms"] <= DL), None)
    if first_dl is not None:
        arm("b_dl", b_modes["E"], b_modes["V"], b_modes["X"], COMMAND_LADDER[first_dl], CAP,
            f"terrain-aware + command deadline {DL:g} ms: X+C ladder step {first_dl} '{COMMAND_LADDER[first_dl][0]}' (proactive), "
            f"{first_dl_rea} '{COMMAND_LADDER[first_dl_rea][0] if first_dl_rea is not None else None}' (reactive)",
            cmd_rea=COMMAND_LADDER[first_dl_rea] if first_dl_rea is not None else None)
        for L in LEVELS[1:]:
            i = next((s for s in lad if s["asr_frames"] == L[3] and s["parse_frames"] == L[3] and s["cap"] == CAP), None)
            if i and i["within"] and i["goal_ms"] <= DL:
                arm("c_dl", L[1], L[2], L[3], next(c for c in COMMAND_LADDER if c[1] == L[3] and c[2] == L[3] and c[3] == CAP),
                    CAP, f"static level '{L[0]}' (first within the cap and the {DL:g} ms command deadline in X+C, proactive), every mode")
                break
    os.makedirs(f"{W}/results", exist_ok=True)
    json.dump(plan, open(f"{W}/results/plan_r2.json", "w"), indent=1, default=str)
    for k, a in plan["arms"].items():
        print(k, a["tables"], a["command"], "goal", a["C"]["goal_ms"], a["seq"])
    for k, s in enumerate(lad):
        print(k, s["name"], s["goal_ms"], s["within"], s["over"], {d: u["frame_max"] for d, u in (s["util"] or {}).items()}, s["P_W"],
              "| rea", lr[k]["goal_ms"], lr[k]["within"], lr[k]["over"])


if __name__ == "__main__":
    main()
