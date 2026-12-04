#!/usr/bin/env python3
"""loco-compound (2026-12-02, PRELIMINARY): per-arm per-mode parameters for the Isaac closed loop (results/params.json) and
the markdown tables of PLAN.md (results/tables.md) from results/plan.json (gen_plan.py).
  report.py"""
import json

W = "/scratch2/dima/loco_compound/board"
import os
VAR = os.environ.get("LC_VARIANT", "")            # "" (phase 1) or "_r2" (phase 3: R2 15 Hz top rung)
P = json.load(open(f"{W}/results/plan{VAR}.json"))
MPC_LAT = {  # per-plan latency of the MPC forms (profiles; board numbers where measured)
    "split": {"plan_ms_p50": 9.1, "plan_ms_p99": 10.28, "first_plan_prewarm_ms": 10.9, "first_plan_cold_ms": 14.7,
              "src": "vq-integ2 in-walker split v4m3@S p99 10.28 ms (planned duration); vq-rt-gantt board run: steady 9.1 ms, "
                     "first plan after a switch 10.9 ms with the 3 ms prewarm, 14.7 ms without"},
    "GPU": {"plan_ms_p50": 17.3, "plan_ms_p99": 18.9, "first_plan_prewarm_ms": None, "first_plan_cold_ms": None,
            "src": "vq-integ2 BIL v4m3 GPU form with keep-warm 30: p50 17.2-17.3, p99 18.5-18.9 ms (C690 rerun); first plan "
                   "after a switch NOT measured (gap)"},
}
SWITCH = {"pro": {"look_ahead_s": 0.5, "src": "vq-rt-gantt board: support net and MPC already running 468 / 489 ms before arrival"},
          "rea": {"first_support_after_arrival_ms": 132, "first_mpc_after_arrival_ms": 115,
                  "src": "vq-rt-gantt board: first outputs 132 / 115 ms after arrival (switch one frame after arrival)"}}
DEV = ("NPU", "A78C", "GPU", "A55")


def util(m):
    U = m["util"]
    out = {}
    for d in DEV:
        if d == "A55":
            v = [U[k] for k in U if k.startswith("A55")]
            out[d] = {"frame_max": max((x["frame_max"] for x in v), default=0.0), "mean": max((x["mean"] for x in v), default=0.0)}
        else:
            out[d] = U.get(d, {"frame_max": 0.0, "mean": 0.0})
    return out


def merge_rea(c):
    """reactive command: the ASR table and the parse table as one window"""
    a, p = c["asr_table"], c["parse_table"]
    Ha, Hp = a["H_ms"], p["H_ms"]
    ua, up = util(a["metrics"]), util(p["metrics"])
    U = {d: {"frame_max": max(ua[d]["frame_max"], up[d]["frame_max"]),
             "mean": round((ua[d]["mean"] * Ha + up[d]["mean"] * Hp) / (Ha + Hp), 3)} for d in DEV}
    R = {}
    for k in set(a["metrics"]["resp"]) | set(p["metrics"]["resp"]):
        xs = [t["metrics"]["resp"][k] for t in (a, p) if k in t["metrics"]["resp"]]
        R[k] = {"p50": xs[-1]["p50"], "max": max(x["max"] for x in xs)}
    Pw = round((a["P_W"] * Ha + p["P_W"] * Hp) / (Ha + Hp), 3)
    return U, R, Pw, Ha + Hp


def row(arm, mode, info, fid, resp, U, Pw, step, extra=None):
    rung, nav, sup, mpc = fid
    r = {"mode": mode, "nav_rung": rung, "nav_hz": nav,
         "perception_resp_ms": resp.get("perception"),
         "support_hz": sup, "support_resp_ms": resp.get("sup") if sup else None,
         "mpc_form": mpc, "mpc_plan_latency": MPC_LAT.get(mpc) if mpc else None,
         "mpc_resp_planned_ms": resp.get("mpc") or resp.get("mpcg"),
         "student_resp_ms": resp.get("stu"), "util": U, "power_W_above_idle": Pw, "ladder": step}
    r.update(extra or {})
    return r


def main():
    params = {"label": "PRELIMINARY: host-planned (XPU-RT CP-SAT mode tables + composite command tables), no board run yet",
              "units": "ms unless named; power W above board idle (idle 6.9-7.5 W)",
              "world_s": {"E": [0, 3], "V": [3, 9], "X": [9, 25], "eou_detection": 12.0, "E2": [25, 30]}, "variant": VAR or "phase 1 (R0 10 Hz top rung)",
              "response_definitions": {
                  "perception_resp_ms": "planned end of the ViPlanner job minus the frame start (camera frame capture assumed at the "
                                        "frame start), p50 / max over the table's frames",
                  "support_resp_ms": "planned support-net end minus its release (frame start)",
                  "student_resp_ms": "planned student end minus its release (20 ms window)",
                  "command": "end-of-utterance detection -> goal (grounding end); add ~0.3 s for end of speech (VAD hangover)",
                  "mode tables": "CP-SAT start times, p50 durations; command tables: list simulation at p50 x 1.05"},
              "mpc_forms": MPC_LAT, "switching": SWITCH, "arms": {}}
    md = []
    M = P["modes"]
    for key, a in P["arms"].items():
        arm, sw = key.rsplit("_", 1)
        rows = []
        for mode, t in (("E", a["tables"]["E"]), ("V", a["tables"]["V"]), ("X", a["tables"]["X"])):
            mi = M[t]
            rows.append(row(arm, mode, mi, mi["fid"], mi["metrics"]["resp"], util(mi["metrics"]), mi["P_W"],
                            {"table": t, "step": mi["step"], "cap_status": mi["cap_status"]}))
        c = a["C"]
        cmd_name = a["command"]
        ent = next(x for x in P["command_ladder"] if x["name"] == cmd_name)
        pt = ent["parse_frames"]
        fid = M[pt]["fid"]
        lad = P["command_ladder"] if sw == "pro" else P["command_ladder_rea"]
        k = [x["name"] for x in P["command_ladder"]].index(cmd_name)
        walked = [{"step": x["name"], "within": x["within"], "over": x["over"], "goal_ms": x["goal_ms"]} for x in lad[:k + 1]]
        if sw == "pro":
            U, R, Pw = util(c["metrics"]), c["metrics"]["resp"], c["P_W"]
            ex = {"command_latency_ms": c["goal_ms"], "asr_end_ms": c.get("asr_planned_end_ms"),
                  "parser_start_ms": c.get("parser_planned_start_ms"), "parser_end_ms": c.get("parser_planned_end_ms"),
                  "command_table_ms": c["H_ms"]}
        else:
            U, R, Pw, Hc = merge_rea(c)
            ex = {"command_latency_ms": c["goal_ms"], "asr_end_ms": c["asr_table"].get("asr_planned_end_ms"),
                  "parser_start_ms": c["parser_planned_start_ms"],
                  "parser_end_ms": round(c["asr_table_ms"] + c["parse_table"]["parser_planned_end_ms"], 2),
                  "command_table_ms": Hc, "asr_table_ms": c["asr_table_ms"]}
        at = ent["asr_frames"] if sw == "pro" else c.get("asr_frames_used") or ("X_s0" if M[ent["asr_frames"]]["H_ms"] != 100.0 else ent["asr_frames"])
        ex["mpc_form_during_asr"] = M[at]["fid"][3]
        if c.get("mpc_outage"):
            ex["mpc_outage_during_asr"] = c["mpc_outage"]
        ex["ladder_walk"] = walked
        rows.append(row(arm, "X+C", c, fid, R, U, Pw, {"command_step": cmd_name, "asr_frames": at, "parse_frames": pt}, ex))
        params["arms"][key] = {"note": a["note"], "switching": sw, "seq": a["seq"], "phases": a["phases"], "tables_dir": a["dir"],
                               "modes": {r["mode"]: r for r in rows}}
        md.append(f"\n### {key}: {a['note']}\n")
        md.append("| mode | table / step | nav rung, Hz | perception ms p50 / max | support Hz, ms p50 / max | MPC form, plan ms, planned resp | "
                  "student ms p50 / max | command ms | U frame max (mean) NPU / A78C / GPU / A55 | W above idle |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            pr = r["perception_resp_ms"] or {}
            sr = r["support_resp_ms"] or {}
            st = r["student_resp_ms"] or {}
            mp = r["mpc_plan_latency"]
            mr = r["mpc_resp_planned_ms"] or {}
            mpc = "-" if not r["mpc_form"] else (f"{r['mpc_form']}, {mp['plan_ms_p50']} / {mp['plan_ms_p99']}, {mr.get('max', '-')}")
            if r["mode"] == "X+C" and r.get("mpc_form_during_asr") and r["mpc_form_during_asr"] != r["mpc_form"]:
                mpc += f" ({r['mpc_form_during_asr']} during the ASR)"
            if r.get("mpc_outage_during_asr"):
                o = r["mpc_outage_during_asr"]
                mpc += f"; ASR blocks split MPC: {o['dropped']} plans dropped, max gap {o['max_plan_gap_ms']} ms"
            u = " / ".join(f"{r['util'][d]['frame_max']:.2f} ({r['util'][d]['mean']:.2f})" for d in DEV)
            lab = r["ladder"].get("step") or r["ladder"].get("command_step")
            tb = r["ladder"].get("table") or f"{r['ladder']['asr_frames']} -> {r['ladder']['parse_frames']}"
            cmdl = f"{r['command_latency_ms']:.0f}" if r.get("command_latency_ms") else "-"
            md.append(f"| {r['mode']} | {tb}: {lab} | {r['nav_rung']}, {r['nav_hz']} | {pr.get('p50', '-')} / {pr.get('max', '-')} | "
                      f"{r['support_hz'] or '-'}" + (f", {sr.get('p50')} / {sr.get('max')}" if r['support_hz'] else "") +
                      f" | {mpc} | {st.get('p50', '-')} / {st.get('max', '-')} | {cmdl} | {u} | {r['power_W_above_idle']:.2f} |")
    md.append("\n### X+C command ladder (alternatives in order; first within the cap wins; b_dl / c_dl also need goal <= "
              f"{P['command_deadline_ms_for_dl_arms']:g} ms)\n")
    md.append("| # | alternative | proactive goal ms | within cap | over | NPU frame max | A78C frame max | W above idle | reactive goal ms | reactive within |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for i, (s, r) in enumerate(zip(P["command_ladder"], P["command_ladder_rea"])):
        U = s["util"] or {}
        md.append(f"| {i} | {s['name']} | {s['goal_ms']:.0f} | {s['within']} | {', '.join(s['over']) or '-'} | "
                  f"{U.get('NPU', {}).get('frame_max', 0):.3f} | {U.get('A78C', {}).get('frame_max', 0):.3f} | {s['P_W']:.2f} | "
                  f"{r['goal_ms']:.0f} | {r['within']} |")
    json.dump(params, open(f"{W}/results/params{VAR}.json", "w"), indent=1)
    open(f"{W}/results/tables{VAR}.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
