#!/usr/bin/env python3
"""PREDECLARE A17 table for the vendor arm on one board: network x build -> metric, bar, pass, latency; and the selection
(fastest passing build; mlp_control/_sd fp32 only, A13a).
  a17_table.py K3|K1 -> results/a17_<board>_vendor.csv, results/a17_<board>_selection.json
Scores: K3 board outputs scored with a17_score.py (dronet*, mlp*, fastdepth, clip, da2), COCO mAP of the K3 EP outputs
(a17/coco/map_ep.out) and host CPU-EP outputs (a15/coco/map.out) for yolov8; latency: A15 isolated medians
(results/bench_k3_a15.jsonl, results/bench_k1_a15.jsonl). K1 accuracy: K1 board outputs where run (a17/k1out), else
the K3 score of the same build marked 'inherited'."""
import json, os, subprocess, sys
import numpy as np
B = sys.argv[1]; A = "/scratch2/dima/vsros_sweep/a7_riscv"
lat = {}
for l in open(os.environ.get("BENCH", f"{A}/results/bench_{B.lower()}_a15.jsonl")):
    r = json.loads(l)
    if r["status"] == "ok": lat[(r["model"], r["variant"], r["rt"])] = r["median_ms"]
def coco(path):
    d = {}
    for l in open(path):
        if "A11MAP" in l:
            m = l.split()[0]; j = json.loads(l.split("A11MAP ", 1)[1]); b = j["build"].replace(f"raw_{m}_", "")
            d[(m, b)] = j["mAP50_95"] * 100
    return d
cep = coco(f"{A}/a17/coco/map_ep.out"); chost = coco(f"{A}/a15/coco/map.out")
if B == "K1":   # K1 EP outputs scored on garden (k1_coco.py): build names raw_<m>_<v>.ep.k1
    k1 = {}
    for fn in (f"{A}/logs/k1_coco.out", f"{A}/logs/k1_coco_rest.out"):
        if os.path.exists(fn):
            for (m, b), val in coco(fn).items(): k1[(m, b.replace(".k1", ""))] = val
    cep_k3 = cep; cep = {**{k: v for k, v in cep_k3.items() if k[1] == "fp16.ep"}, **k1}   # fp16 EP: inherited from the K3 EP
score_cache = {}
def score(net, path):
    if path not in score_cache:
        out = subprocess.run([f"{A}/venv/bin/python", f"{A}/scripts/a17_score.py", net, path], capture_output=True, text=True).stdout
        score_cache[path] = json.loads(out.strip().split("\n")[-1])
    return score_cache[path]
rows = []
NETS = ["mlp_control", "mlp_control_sa", "mlp_control_sd", "mlp_control_sf", "dronet", "dronet_sb", "dronet_sc", "dronet_sd",
        "dronet_se", "dronet_sf", "dronet_sg", "yolov8_nano", "yolov8_nano_sc", "yolov8_nano_se", "yolov8_nano_sf", "yolov8_nano_sh", "fastdepth"]
for m in NETS:
    for v in ("fp32", "fp16", "qdq_s8", "qdq_u8"):
        for rt in ("cpu", "ep"):
            r = dict(board=B, network=m, build=f"{v} {rt}", latency_ms=lat.get((m, v, rt)), metric="", value="", bar="", passed="", source="")
            if m.startswith("yolov8"):
                fp = chost.get((m, "fp32"))
                r.update(metric="COCO mAP@0.5:0.95 (500)", bar=f">= {fp - 1.0:.2f} (fp32 {fp:.2f} - 1.0)")
                if rt == "ep" and (m, f"{v}.ep") in cep:
                    val = cep[(m, f"{v}.ep")]; r.update(value=round(val, 2), passed=val >= fp - 1.0,
                                                     source=("K1 EP board outputs" if (B == "K1" and v != "fp16") else "K3 EP board outputs" + (" (inherited)" if B == "K1" else "")))
                elif rt == "cpu" and (m, v) in chost:
                    val = chost[(m, v)]; r.update(value=round(val, 2), passed=val >= fp - 1.0, source="host ORT CPU EP (same graph)")
            else:
                f = f"{A}/a17/vout/{m}.{v}.{rt}.npy"
                if B == "K1":
                    f1 = f"{A}/a17/k1out/{m}.{v}.{rt}.out"
                    if os.path.exists(f1):
                        n = {"dronet": 200}.get(m[:6], 1608); y = np.fromfile(f1, np.float32); np.save("/tmp/claude-1172/k1tmp.npy", y.reshape(n, -1))
                        s = score(m, "/tmp/claude-1172/k1tmp.npy"); score_cache.pop("/tmp/claude-1172/k1tmp.npy")
                        r.update(metric=s["metric"], value=s["value"], bar=s["bar"], passed=s["passed"], source="K1 board outputs")
                        rows.append(r); continue
                if os.path.exists(f):
                    s = score(m, f); r.update(metric=s["metric"], value=s["value"], bar=s["bar"], passed=s["passed"],
                                              source="K3 board outputs" + (" (inherited)" if B == "K1" else ""))
                elif os.path.exists(f"{A}/a17/vout/{m}.{v}.{rt}.FAILED") or (B == "K3" and r["latency_ms"] is None):
                    r.update(passed=False, source="build fails (abort / op compile failure)")
            if r["latency_ms"] is None and r["passed"] == "": r.update(passed=False, source="build fails on this board")
            rows.append(r)
import csv
with open(os.environ.get("TABOUT", f"{A}/results/a17_{B.lower()}_vendor.csv"), "w") as f:
    w = csv.DictWriter(f, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
sel = {}
for m in NETS:
    c = [r for r in rows if r["network"] == m and r["passed"] is True and r["latency_ms"] is not None
         and (not m in ("mlp_control", "mlp_control_sd") or r["build"].startswith("fp32"))]
    if c:
        b = min(c, key=lambda r: r["latency_ms"]); v, rt = b["build"].split()
        sel[m] = dict(runtime=rt, precision=v, median_ms=b["latency_ms"], metric=b["metric"], value=b["value"], source=b["source"])
    else:
        sel[m] = None
json.dump(sel, open(os.environ.get("SELOUT", f"{A}/results/a17_{B.lower()}_selection.json"), "w"), indent=1)
for m, s in sel.items(): print(m, (s["precision"], s["runtime"], round(s["median_ms"], 3), s["value"]) if s else "DROPPED")
