#!/usr/bin/env python3
"""vq-concurrent measurement B summary: each component isolated vs concurrent, wake-up sweeps."""
import os
import json
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # gen_conc / analyze_conc
import analyze_conc as ac  # noqa: E402

W = ac.W
R = f"{W}/out/runs"
out = {}


def have(run):
    return os.path.exists(f"{R}/{run}.0.csv")


def comp(d, keys=("resp_p50", "resp_p90", "resp_p99", "resp_max", "resp_std", "miss", "n")):
    return {k: d.get(k) for k in keys} if d else None


def walker(run, table, nodes):
    if not have(run):
        return None
    X = ac.analyze(run, f"{W}/tabs/b/{table}")
    o = {n: comp(X["nodes"].get(n)) for n in nodes if n in X["nodes"]}
    o["vipl_age"] = (X["nodes"].get("vipl", {}).get("path_age_mean"), X["nodes"].get("vipl", {}).get("path_age_max"))
    o["npu_dsp_frac"] = X.get("npu_dsp_frac")
    o["gmpc_dev_med"] = X.get("gmpc_dev_med")
    o["gmpc_pre_med"] = X.get("gmpc_pre_med")
    o["power_W"] = X.get("power_W")
    if os.path.exists(f"{R}/{run}.stu.0.csv"):
        S = ac.analyze(f"{run}.stu", f"{W}/tabs/b/student_cpu.table", window_ns=X["window_ns"], save=False)
        o["student_cpu"] = comp(S["nodes"].get("locoh"))
    if os.path.exists(f"{R}/{run}.gmpc"):
        o["mpc_neon"] = ac.gmpc_trace(f"{R}/{run}.gmpc", window_ns=X["window_ns"])
    if os.path.exists(f"{R}/{run}.clk"):
        o["clk"] = ac.clk_summary(f"{R}/{run}.clk")
    return o


out["npu_alone"] = walker("B_npu", "npu.table", ("yolo", "da2", "clip", "vipl"))
out["npus_alone"] = walker("B_npus", "npus.table", ("yolo", "da2", "clip", "vipl", "loco"))
if have("B_student.stu"):
    out["student_alone"] = {"student_cpu": comp(ac.analyze("B_student.stu", f"{W}/tabs/b/student_cpu.table", save=False)["nodes"]["locoh"])}
for cfg in ("light", "middle", "heavy"):
    out[f"mpc_{cfg}_alone"] = walker(f"B_mpc_{cfg}", f"mpc_{cfg}.table", ("mpc",))
    out[f"npu+mpc_{cfg}"] = walker(f"B_npumpc_{cfg}", f"npu_mpc_{cfg}.table", ("yolo", "da2", "clip", "vipl", "mpc"))
    out[f"npu+mpc_{cfg}+student_cpu"] = walker(f"B_conc_{cfg}", f"npu_mpc_{cfg}.table", ("yolo", "da2", "clip", "vipl", "mpc"))
for k, r in (("mpc_light_10Hz", "B_mpc_light10"), ("mpc_light_10Hz_prewarm2", "B_mpc_light10_pw"), ("mpc_light_10Hz_prewarm12", "B_mpc_light10_pw12")):
    out[k] = walker(r, "mpc_light10.table", ("mpc",))
for cfg in ("light", "heavy"):
    p = f"{R}/B_mneon_{cfg}.gmpc"
    if os.path.exists(p):
        out[f"mpcneon_{cfg}_alone"] = {"mpc_neon": ac.gmpc_trace(p)}
    for px in ("3", "7"):
        k = f"B_mneon_{cfg}_px{px}"
        out[f"mpcneon_{cfg}+npus_proxy_cpu{px}"] = walker(k, "npus_long.table", ("yolo", "da2", "clip", "vipl", "loco"))
for w in ("W_gpu", "W_gpuwarm", "W_npu", "W_npunoew"):
    if os.path.exists(f"{W}/logs/{w}.log"):
        out[w] = ac.wake_summary(f"{W}/logs/{w}.log")
json.dump(out, open(f"{W}/results/B_summary.json", "w"), indent=1)
for k, v in out.items():
    if v is None:
        continue
    if k.startswith("W_"):
        continue
    s = []
    for n in ("yolo", "da2", "clip", "vipl", "loco", "mpc", "student_cpu", "mpc_neon"):
        if v.get(n):
            d = v[n]
            s.append(f"{n} {d.get('resp_p50')}/{d.get('resp_p99')}/{d.get('resp_max')} sd {d.get('resp_std')} miss {d.get('miss')}")
    print(f"{k}: " + " | ".join(s))
