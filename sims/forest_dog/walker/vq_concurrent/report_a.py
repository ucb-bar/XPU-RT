#!/usr/bin/env python3
"""vq-concurrent measurement A summary: measured (board) vs XPU-RT planned vs the light-percep analytical (fluid) model."""
import os
import json
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # gen_conc / analyze_conc
import analyze_conc as ac  # noqa: E402

W = ac.W
PL = json.load(open(f"{W}/tabs/ev/planned.json"))
P = json.load(open(f"{W}/tabs/prof_all.json"))
CH = sum(P["svla"])                      # in-walker chunk (fine groups back to back)
REPORT_ANALYTIC = {"R0": (180, 227), "R2": (119, 138), "R3": (109, None), "R5": (100, 114)}   # light-percep REPORT (79.1 ms chunk)
RUNGLOAD = {"R0": P["clip352"], "R2": P["clip160"], "R3": P["clip160"], "R5": P["clip160"]}
DA2 = {"R0": P["da2_252"], "R2": P["da2_252"], "R3": P["da2_210"], "R5": P["da2_154"]}


def fluid(rung, student):
    load = sum(RUNGLOAD[rung]) + sum(DA2[rung]) + sum(P["vipl"]) + sum(P["yolo"]) + (5 * sum(P["loco"]) if student else 0)
    return CH / (1 - load / 100.0), load


rows, out = [], {}
for rung in ("R0", "R2", "R3", "R5"):
    for st in ("", "ns"):
        for pat in ("single", "burst", "burst3", "none"):
            tag = f"{rung}{st}_{pat}"
            for arm in ("x", "b"):
                run = f"A_{arm}_{tag}"
                if not os.path.exists(f"{W}/out/runs/{run}.0.csv"):
                    continue
                R = ac.analyze(run, f"{W}/tabs/ev/{arm}_{tag}.table")
                n = R["nodes"]
                f, load = fluid(rung, st == "")
                sv = n.get("svla", {})
                rec = {"run": run, "rung": rung, "student": st == "", "pattern": pat, "arm": "XPU-RT" if arm == "x" else "baseline",
                       "svla_by_inst": sv.get("by_inst"), "svla_p50": sv.get("resp_p50"), "svla_max": sv.get("resp_max"),
                       "planned_svla": {k: round(v["resp"], 1) for k, v in PL[tag]["planned_svla"].items()} if arm == "x" and tag in PL else None,
                       "fluid_ms": round(f, 1), "npu_load_ms_per_100": round(load, 1), "report_analytic": REPORT_ANALYTIC[rung],
                       "miss": {k: f"{v.get('miss', 0)}/{v.get('n', 0)}" for k, v in n.items() if "n" in v},
                       "resp_max": {k: v.get("resp_max") for k, v in n.items() if "n" in v},
                       "loco_p99": n.get("loco", {}).get("resp_p99"),
                       "vipl_p50": n.get("vipl", {}).get("resp_p50"), "path_age_mean": n.get("vipl", {}).get("path_age_mean"),
                       "path_age_max": n.get("vipl", {}).get("path_age_max"), "npu_dsp_frac": R.get("npu_dsp_frac"),
                       "power_W": R.get("power_W")}
                out[run] = rec
                print(ac.line(R))
json.dump(out, open(f"{W}/results/A_summary.json", "w"), indent=1)

# markdown table
L = ["| rung | student | events | arm | SmolVLA release->result ms (per event: p50/max) | planned | fluid model | misses student / YOLO / ViPlanner | ViPlanner p50 ms | path age mean / max ms | NPU busy |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in out.values():
    sv = " ; ".join(f"{v['p50']:.0f}/{v['max']:.0f}" for v in (r["svla_by_inst"] or {}).values()) or "-"
    pl = " ; ".join(f"{v:.0f}" for v in (r["planned_svla"] or {}).values()) or "-"
    m = r["miss"]
    L.append(f"| {r['rung']} | {'NPU' if r['student'] else 'none'} | {r['pattern']} | {r['arm']} | {sv} | {pl} | "
             f"{r['fluid_ms'] if r['pattern'] != 'none' else '-'} | {m.get('loco', '-')} / {m.get('yolo', '-')} / {m.get('vipl', '-')} | "
             f"{r['vipl_p50']} | {r['path_age_mean']} / {r['path_age_max']} | {r['npu_dsp_frac']} |")
open(f"{W}/results/A_table.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
