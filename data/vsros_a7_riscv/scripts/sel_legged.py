#!/usr/bin/env python3
"""A7 legged selection: accuracy from the board outputs (legged_metrics.py, vs fp32 PyTorch) + isolated node-job
latency; correct = acc and time ok, no NaN/Inf, rel_l2_mean <= max(2 x deployed ModelBlaster build rel_l2_mean, 0.02);
fastest correct per network. Writes results/k3_legged/{candidates,selection}_existing_rt.{csv,json} and the board cfgs."""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, legged_metrics as LM
A = "/scratch2/dima/vsros_sweep/a7_riscv"; L = f"{A}/legged"; O = f"{A}/results/k3_legged"; os.makedirs(O, exist_ok=True)
rows = [json.loads(l) for l in open(f"{A}/results/bench_legged_k3.jsonl")]
last = {}
for r in rows: last[(r["net"], r["variant"], r["rt"], r["mode"])] = r
NET = {"dlm": "dlm", "vipl": "vipl", "viplx": "vipl", "da2": "da2", "clip": "clip", "svla": "svla"}
mb = {n: LM.evaluate(n, np.fromfile(f"{L}/mbout/{n}.out", np.float32)) for n in ("dlm", "vipl", "da2", "clip", "svla")}
RTN = {"cpu": "ORT CPU EP (MLAS)", "ep": "SpaceMIT EP (no options)",
       "mix": "per graph: vision SpaceMIT EP fp16, prefix ORT CPU EP fp32, step SpaceMIT EP fp16"}
cands, sel = [], {}
for (m, v, rt, mode), r in sorted(last.items()):
    if mode != "acc": continue
    net = NET[m]; t = last.get((m, v, rt, "time"), {})
    c = dict(network=net, model_file=m, runtime=rt, precision=v, acc_status=r["status"][:120], time_status=t.get("status", "missing")[:120],
             latency_ms=t.get("median_ms"), mb_rel_l2=mb[net]["rel_l2_mean"], mb_task=mb[net]["task"],
             mb_task_val=mb[net].get("task_val_max", mb[net]["task_val"]), threshold=max(2 * mb[net]["rel_l2_mean"], 0.02))
    f = f"{L}/vout/{m}.{v}.{rt}.bin"
    if r["status"] == "ok" and os.path.exists(f):
        e = LM.evaluate(net, np.fromfile(f, np.float32))
        c.update(rel_l2=e.get("rel_l2_mean"), max_abs=e.get("max_abs"), nan=e.get("nan"), task_val=e.get("task_val_max", e.get("task_val")))
    c["correct"] = bool(c.get("rel_l2") is not None and not c.get("nan") and c["rel_l2"] <= c["threshold"]
                        and t.get("status") == "ok")
    cands.append(c)
    if c["correct"] and (net not in sel or c["latency_ms"] < sel[net]["latency_ms"]): sel[net] = c
keys = ["network", "model_file", "runtime", "precision", "latency_ms", "rel_l2", "max_abs", "task_val", "mb_rel_l2", "mb_task", "mb_task_val",
        "threshold", "correct", "nan", "acc_status", "time_status"]
with open(f"{O}/candidates_existing_rt.csv", "w") as f:
    w = csv.DictWriter(f, keys, extrasaction="ignore"); w.writeheader(); w.writerows(cands)
with open(f"{O}/selection_existing_rt.csv", "w") as f:
    w = csv.writer(f); w.writerow(["board", "network", "runtime", "precision", "latency_ms", "rel_l2", "task_metric", "task_val", "mb_rel_l2",
                                   "mb_task_val", "threshold", "note"])
    for net in ("dlm", "vipl", "da2", "clip", "svla"):
        c = sel.get(net)
        if c: w.writerow(["K3", net, RTN[c["runtime"]], c["precision"] + (" (Expand target shape written out)" if c["model_file"] == "viplx" else ""),
                          f"{c['latency_ms']:.3f}", f"{c['rel_l2']:.5f}", c["mb_task"], c["task_val"], f"{c['mb_rel_l2']:.5f}", c["mb_task_val"],
                          f"{c['threshold']:.5f}", ""])
        else: w.writerow(["K3", net, "-", "-", "", "", mb[net]["task"], "", f"{mb[net]['rel_l2_mean']:.5f}", "", "", "no correct build: dropped"])
NODES = {"legged_nav": {"loco": "dlm", "viplanner": "vipl", "da2_depth_2hz": "da2", "clipseg": "clip"},
         "legged_vla": {"loco": "dlm", "viplanner": "vipl", "smolvla": "svla"}}
json.dump({"nets": {n: {k: c[k] for k in ("model_file", "runtime", "precision", "latency_ms", "rel_l2")} for n, c in sel.items()},
           "cells": NODES, "mb": mb}, open(f"{O}/selection_existing_rt.json", "w"), indent=1)
M = "/root/dima_k3_mmkopt"
os.makedirs(f"{L}/cfg", exist_ok=True)
for fam, nodes in NODES.items():
    src = [l.split() for l in open(f"/scratch2/dima/vsros_sweep/k3_synth/board/up/cfg/{fam}.ros") if l.strip() and not l.startswith("#")]
    out = [f"# {fam}: NODE PERIOD_MS N_INST DEADLINE_MS -- job (A7 selection)"]
    for x in src:
        node, per, ni, dl = x[:4]; net = nodes[node]; c = sel.get(net)
        if not c: out.append(f"# {node} dropped (no correct build)"); continue
        f = lambda p: f"onnx/{c['model_file'] if p is None else p}.{c['precision']}.onnx"
        job = {"dlm": f"ddpm {c['runtime']} {f(None)} data/dlm.win_5.bin data/dlm.sched_5.bin data/dlm.temb.bin",
               "vipl": f"run {c['runtime']} {f(None)} {M}/vipl/in1.bin", "da2": f"run {c['runtime']} {f(None)} {M}/da2/in1.bin",
               "clip": f"run {c['runtime']} {f(None)} {M}/clip/in1.bin",
               "svla": (f"chunk ep,cpu,ep onnx/svla_vision.fp16.onnx onnx/svla_prefix.fp32.onnx onnx/svla_step.fp16.onnx {M}/svla/obs_L6.bin onnx/svla_temb.bin"
                        if c["runtime"] == "mix" else
                        f"chunk {c['runtime']} {f('svla_vision')} {f('svla_prefix')} {f('svla_step')} {M}/svla/obs_L6.bin onnx/svla_temb.bin")}[net]
        out.append(f"{node} {per} {ni} {dl} -- {job}")
    open(f"{L}/cfg/a7_{fam}.cfg", "w").write("\n".join(out) + "\n")
for net in ("dlm", "vipl", "da2", "clip", "svla"):
    c = sel.get(net); print(net, "MB", round(mb[net]["rel_l2_mean"], 5), mb[net]["task"], mb[net].get("task_val_max", mb[net]["task_val"]), "->",
                            (c["model_file"], c["runtime"], c["precision"], round(c["latency_ms"], 2), round(c["rel_l2"], 5), c["task_val"]) if c else "DROPPED")
