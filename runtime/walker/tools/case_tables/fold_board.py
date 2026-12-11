#!/usr/bin/env python3
"""case-tables: fold the board runs into the case runner's schedule tables (isaac_hybrid.py --sched).
Per arm x design speed and board mode (E, V, G, X and their +C), the board value is the median over the set's runs of the
per-run p50: navigation response (frame -> ViPlanner end) -> nav_lat_ms, support response -> sup_lat_ms, student response
-> stu_ms, MPC plan time -> mpc_ms, NPU busy -> U_npu, INA232 phase mean (whole board) -> power_W; command latency (end-of-
utterance detection -> goal) of the +C composite -> cmd_lat_ms of the mode and of its +C. Planned values are kept under
"planned". ref is not board-run (no cap; isolated latencies, PREDECLARE section 3): its host-model file is carried over
with "src" saying so.
  fold_board.py OUT_DIR [RUN ...]   (RUN = tag, metrics in tables/xfer/<tag>/out/run/<tag>_metrics.json)"""
import glob, json, os, statistics, sys

V = "/scratch2/dima/case_study/tables"
OUT = sys.argv[1]
SETS = json.load(open(f"{V}/sets.json"))
M = {}
for f in sorted(glob.glob(f"{V}/xfer/*/out/run/*_metrics.json")):
    d = json.load(open(f))
    M.setdefault(d["set"], []).append(d)


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 2) if xs else None


summary = {}
for name, s in SETS.items():
    runs = M.get(name, [])
    if not runs:
        print("no runs for", name)
        continue
    for member in [m_ for x in s["members"] for m_ in ([x, x.replace("pro_", "rea_")] if x.startswith("pro_") else [x])]:
        arm, v = member.split("_v")       # rea: the pro tables with reactive switching (same board runs)
        T = json.load(open(f"{V}/sched_planned/{member}.json"))
        mods = {}
        for m in "EVGX":
            for key in (m, m + "C"):
                P = [p for r in runs for p in r["phases"] if p["phase"] == key]
                e = dict(T["modes"][key])
                e["planned"] = {k: e[k] for k in ("nav_lat_ms", "sup_lat_ms", "stu_ms", "mpc_ms", "U_npu", "power_W")}
                e["nav_lat_ms"] = med([p["perception_resp_ms"]["p50"] for p in P])
                e["sup_lat_ms"] = med([p["support_resp_ms"]["p50"] for p in P]) if e["sup_hz"] else 0.0
                e["stu_ms"] = med([p["student_resp_ms"]["p50"] for p in P])
                if m in "GX":
                    e["mpc_ms"] = med([p["mpc_plan_ms"]["p50"] for p in P])
                e["U_npu"] = med([p["busy"]["NPU"] for p in P])
                e["power_W"] = med([p["power_W"] for p in P])
                e["board"] = {"runs": len(runs), "phases": len(P),
                              "student_p99_ms": med([p["student_resp_ms"]["p99"] for p in P]),
                              "perception_max_ms": max([p["perception_resp_ms"]["max"] or 0 for p in P] or [0]),
                              "npu_100ms_max": max([p["npu_100ms_max"] for p in P] or [0]),
                              "misses": sum(sum(p["misses"].values()) for p in P), "sheds": sum(sum(p["sheds"].values()) for p in P),
                              "failed": sum(sum(p["failed"].values()) for p in P)}
                fb = [k for k in ("nav_lat_ms", "sup_lat_ms", "stu_ms", "mpc_ms", "U_npu", "power_W") if e[k] is None]
                for k in fb:
                    e[k] = e["planned"][k]
                if fb:
                    e["board"]["planned_fallback"] = fb
                if key.endswith("C"):
                    e["board"]["command_goal_ms"] = [p["command"]["goal_ms"] for p in P]
                    e["board"]["asr_form"] = sorted({p["command"]["asr_form"] or "-" for p in P})
                mods[key] = e
        cl = {}
        for m in "EVGX":
            g = med(mods[m + "C"]["board"]["command_goal_ms"])
            cl[m] = cl[m + "C"] = g
        T.update(modes=mods, cmd_lat_ms=cl, planned_cmd_lat_ms=T["cmd_lat_ms"],
                 src=f"XPU-RT plan (case-tables) board-run on the VENTUNO Q ({len(runs)} runs of set {name}: "
                     f"{', '.join(r['tag'] for r in runs)}); medians of per-run p50; planned values under 'planned'")
        json.dump(T, open(f"{OUT}/{member}.json", "w"), indent=1, default=str)
        summary[member] = {k: (d["rung"], d["nav_hz"], d["sup_hz"], d["nav_lat_ms"], d["sup_lat_ms"], d["stu_ms"], d.get("mpc_ms"),
                               d["U_npu"], d["power_W"], d["board"]["misses"], d["board"]["sheds"], d["board"]["failed"]) for k, d in mods.items()}
        summary[member]["cmd"] = cl
json.dump(summary, open(f"{V}/board_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=0)[:3000])
# TABLES.md (the summary next to the schedule JSONs): per arm x speed the board-run tables
L = ["| v m/s | arm | E | V | G | X | E+C / V+C / G+C / X+C (cmd ms) | v_max E / V / X / X+C |", "|---|---|---|---|---|---|---|---|"]
for v in ("1.0", "1.5", "2.0", "2.5"):
    for arm in ("pro", "rea", "static", "slow"):
        p = f"{OUT}/{arm}_v{v}.json"
        if not os.path.exists(p):
            continue
        T = json.load(open(p))
        Mo = T["modes"]
        cell = lambda k: (f"{Mo[k]['rung']} {Mo[k]['nav_hz']}/{Mo[k]['sup_hz']} Hz nav {Mo[k]['nav_lat_ms']} sup {Mo[k]['sup_lat_ms']} "  # noqa: E731
                          f"U {Mo[k]['U_npu']} {Mo[k]['power_W']} W")
        cc = " / ".join(f"{Mo[k + 'C']['rung']} {Mo[k + 'C']['nav_hz']}/{Mo[k + 'C']['sup_hz']} ({T['cmd_lat_ms'][k]:.0f})" for k in "EVGX")
        vm = " / ".join(str(Mo[k].get("v_max", "-")) for k in ("E", "V", "X", "XC"))
        L.append(f"| {v} | {arm} | {cell('E')} | {cell('V')} | {cell('G')} | {cell('X')} | {cc} | {vm} |")
L.append("")
L.append("Board-run XPU-RT tables (case-tables, VENTUNO Q, medians of per-run p50 over 3 runs); ref is not board-run "
         "(host-model isolated latencies, ref_v*.json unchanged). nav = frame -> ViPlanner end ms, sup = support response ms, "
         "U = NPU busy, W = INA232 whole-board mean.")
open(f"{OUT}/TABLES.md", "w").write("\n".join(L) + "\n")
