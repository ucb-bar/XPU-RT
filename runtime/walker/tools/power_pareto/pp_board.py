#!/usr/bin/env python3
"""power-pareto: board-measured Pareto points (analyze_pp.py metrics of the b_* runs) next to their predictions
(profiled per-node model, chosen fits, device statics summed / shared; the fitted C773 model on the same table) ->
results/board_points.{json,md}"""
import json, os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/scratch2/dima/power_pareto/XPU-RT/runtime/walker/tools")
sys.path.insert(0, "/scratch2/dima/power_pareto/XPU-RT/runtime/walker/tools/loco_compound")
import pp_power as PP
import xw_table as xt
import compound as K

W = "/scratch2/dima/power_pareto"
RUNS = {"b_G_r1": "b_G", "b_X_r1": "b_X", "b_C_r1": "b_C", "b_D_dcvs0": "b_D", "b_D_burst": "b_D", "b_P_r1": "b_P"}
MODE = {"GS25": ("G", "S", "R3 25 Hz"), "GG25": ("G", "G", "R3 25 Hz"), "GB25": ("G", "B4", "R3 25 Hz"), "GS20": ("G", "S", "R3 20 Hz"),
        "GS15": ("G", "S", "R3 15 Hz"), "XS25": ("X", "S", "R3 25 Hz + sup 5"), "XG25": ("X", "G", "R3 25 Hz + sup 5"),
        "XB25": ("X", "B4", "R3 25 Hz + sup 5"), "ES25": ("E", None, "R3 25 Hz"), "EG25": ("E", None, "R3 25 Hz, map GPU, VAD A78C"),
        "E215": ("E", None, "R2 15 Hz"), "GSpk10": ("G", "S", "R3 25 Hz, peak cap 10 W"), "GGpk88": ("G", "G", "R3 25 Hz, peak cap 8.8 W")}
FORM = {"nB4": "asrn_B4", "nB4s": "asrn_B4", "nB1": "asrn_B1", "nL2": "asrn_L2", "cB4": "asrc_B4", "cB1": "asrc_B1"}


def fitted(path):
    T = xt.read_table(path)
    if any(n["model"] in ("v4m3", "asrc") for n in T["nodes"]):
        return None
    try:
        return K.table_power(T)[0]
    except KeyError:                    # the fitted model has no NPU-encoder ASR form (wenc)
        return None


def main():
    P = PP.load_profile()
    modes, cmd = [], []
    for run, st in RUNS.items():
        f = f"{W}/xfer/{run}/out/run/{run}_metrics.json"
        if not os.path.exists(f):
            continue
        M = json.load(open(f))
        by = {}
        for ph in M["phases"]:
            by.setdefault(ph["phase"], []).append(ph)
        for k, phs in by.items():
            tab = f"{W}/stage/tabs/{st}/{phs[0]['table']}"
            if k in MODE:
                m, mpc, fid = MODE[k]
                lat = "mpc_resp_ms" if m in "GX" else "perception_resp_ms"
                d = dict(run=run, key=k, mode=m, mpc=mpc, fidelity=fid, dvfs=("NPU DCVS default" if "dcvs0" in run else "burst"),
                         P_meas_W=statistics.mean(p["power_above_idle_W"] for p in phs),
                         lat_meas_ms=statistics.median(p[lat]["p50"] for p in phs if p[lat]["p50"] is not None),
                         lat_meas_p99_ms=max(p[lat]["p99"] for p in phs if p[lat]["p99"] is not None),
                         nav_meas_ms=statistics.median(p["perception_resp_ms"]["p50"] for p in phs),
                         stu_p99_ms=max(p["student_resp_ms"]["p99"] or 0 for p in phs),
                         misses=sum(sum(p["misses"].values()) for p in phs), sheds=sum(sum(p["sheds"].values()) for p in phs),
                         P_prof_sum_W=PP.table_power(tab, "case", "chosen", P), P_prof_max_W=PP.table_power(tab, "case", "chosen", P, agg="max"),
                         P_prop_W=PP.table_power(tab, "case", "prop", P), P_fitted_W=fitted(tab))
                modes.append(d)
            elif k.rstrip("C") in FORM:
                kk = k.rstrip("C") if k.endswith("C") and k.rstrip("C") in FORM else k
                c = [p["command"] for p in phs if p.get("command")]
                gs = [x["goal_ms"] for x in c if x["goal_ms"]]
                asr = [x["asr_end_ms"] for x in c if x["asr_end_ms"]]
                d = dict(run=run, key=kk, form=FORM[kk], cap=0.8 if kk == "nB4s" else 0.91,
                         goal_meas_s=statistics.median(gs) / 1e3 if gs else None, goals_s=[round(g / 1e3, 3) for g in gs],
                         asr_meas_ms=statistics.median(asr) if asr else None, completed=f"{len(gs)}/{len(c)}",
                         P_meas_W=statistics.mean(p["power_above_idle_W"] for p in phs),
                         P_prof_W=PP.table_power(tab, "case", "chosen", P), P_prof_max_W=PP.table_power(tab, "case", "chosen", P, agg="max"),
                         P_fitted_W=fitted(tab), sheds=sum(sum(p["sheds"].values()) for p in phs),
                         failed=sum(sum(p["failed"].values()) for p in phs), n=len(phs))
                cmd.append(d)
    json.dump({"modes": modes, "cmd": cmd}, open(f"{W}/results/board_points.json", "w"), indent=1)
    L = ["| run | point | mode | MPC | fidelity | NPU | measured W above idle | profiled (statics summed / shared / none) W | fitted W | latency p50 / p99 ms | nav p50 ms | student p99 ms | misses / sheds |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in modes:
        L.append(f"| {d['run']} | {d['key']} | {d['mode']} | {d['mpc'] or '-'} | {d['fidelity']} | {d['dvfs']} | {d['P_meas_W']:.2f} | "
                 f"{d['P_prof_sum_W']:.2f} / {d['P_prof_max_W']:.2f} / {d['P_prop_W']:.2f} | {d['P_fitted_W'] if d['P_fitted_W'] is None else round(d['P_fitted_W'], 2)} | "
                 f"{d['lat_meas_ms']} / {d['lat_meas_p99_ms']} | {d['nav_meas_ms']} | {d['stu_p99_ms']} | {d['misses']} / {d['sheds']} |")
    L += ["", "| run | command point | ASR form | parser cap | goal s (measured) | ASR end ms | command-phase W above idle | profiled (summed / shared) W | fitted W | sheds / failed | commands completed |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in cmd:
        L.append(f"| {d['run']} | {d['key']} | {d['form']} | {d['cap']} | {d['goal_meas_s']} | {d['asr_meas_ms']} | {d['P_meas_W']:.2f} | "
                 f"{d['P_prof_W']:.2f} / {d['P_prof_max_W']:.2f} | {d['P_fitted_W'] if d['P_fitted_W'] is None else round(d['P_fitted_W'], 2)} | {d['sheds']} / {d['failed']} | {d['completed']} |")
    open(f"{W}/results/board_points.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
