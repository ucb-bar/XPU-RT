#!/usr/bin/env python3
"""A17 absolute accuracy bars on the VENTUNO: network x build table (ours A9 and vendor QNN/QAIRT) and the new vendor
selection (fastest build that passes). Writes results/a17_accuracy_table.csv and results/a17_vendor_selection.csv."""
import csv, json, os, re, subprocess, sys
import numpy as np

A = "/scratch2/dima/vsros_sweep/a9_ventuno"; A7 = "/scratch2/dima/vsros_sweep/ventuno/a7"; Y = "/scratch2/dima/vsros_sweep/a11_yolo"
P = "/scratch2/dima/k3_rt/venv/bin/python"
sys.path.append(f"{A7}/pylib"); import onnx  # noqa: E402
FP32_MAP = {"yolov8_nano": 16.98, "yolov8_nano_sc": 12.52, "yolov8_nano_se": 20.92, "yolov8_nano_sf": 24.37}   # A11 table
RES = {"yolov8_nano": 160, "yolov8_nano_sc": 128, "yolov8_nano_se": 192, "yolov8_nano_sf": 224,
       "dronet": 112, "dronet_sb": 48, "dronet_sc": 64, "dronet_sd": 80, "dronet_se": 112, "dronet_sf": 128, "dronet_sg": 144}
sel9 = list(csv.DictReader(open(f"{A}/results/selection_table.csv")))
a15 = {r["network"]: r for r in csv.DictReader(open(f"{A}/results/a15_vendor_selection.csv"))}
lat = {}
for l in open(f"{A}/logs/a15_eval.out"):
    m = re.match(r"A15 (\S+) (\S+) RESULT iters .* median_ms ([\d.]+)", l)
    if m: lat[(m.group(1), m.group(2).replace("_a15", ""))] = float(m.group(3))


def ours_lat(n):
    r = [x for x in sel9 if x["network"] == n and x["selected"] == "True"]
    return (float(r[0]["latency_ms"]), r[0]["config"]) if r else (None, "")


def vendor_out(n, d, cnt):
    order = [o.name for o in onnx.load(f"{A7}/m/{n}/{n}.onnx", load_external_data=False).graph.output]
    def fn(i, nm):
        for c in (f"{nm}.raw", f"_{nm}.raw"):
            p = f"{d}/Result_{i}/{c}"
            if os.path.exists(p): return p
        raise SystemExit(f"missing {d} {i} {nm}")
    return np.stack([np.concatenate([np.fromfile(fn(i, nm), np.float32) for nm in order]) for i in range(cnt)])


def coco(n, raw):
    out = subprocess.run([P, "-I", f"{Y}/scripts/coco_eval.py", f"{Y}/data/coco_val2017_500/annotations/instances_val2017.json",
                          (f"{A}/yolo_eval/x160.npz" if RES[n] == 160 else f"{A}/a17/yolo/x{RES[n]}.npz"), str(RES[n]), raw],
                         capture_output=True, text=True, cwd=f"{Y}/scripts").stdout
    m = re.search(r'"mAP50_95": ([\d.]+), "mAP50": ([\d.]+)', out)
    return 100 * float(m.group(1)), 100 * float(m.group(2))


rows = []
OUT = f"{A}/a17/board_out"
for n in ["yolov8_nano", "yolov8_nano_sc", "yolov8_nano_se", "yolov8_nano_sf"]:
    bar = FP32_MAP[n] - 1.0
    raw = f"{A}/yolo_eval/raw_ours_int8_k3ir.npz" if n == "yolov8_nano" else f"{A}/a17/yolo/raw_ours_{n}.npz"
    m, m50 = coco(n, raw)
    rows.append(dict(network=n, build="ours int8 (k3ir dynamic per-row)", metric="COCO mAP@0.5:0.95 (500, A11)", value=round(m, 2),
                     bar=f">= {bar:.2f}", passes=m >= bar, latency_ms=ours_lat(n)[0], note=f"mAP50 {m50:.2f}; backend {ours_lat(n)[1]}"))
    for v in ("w8a8", "fp16"):
        d = f"{A}/yolo_eval/board/{'w8a8_a15' if v == 'w8a8' else 'fp16'}" if n == "yolov8_nano" else f"{OUT}/{n}_{v}"
        y = vendor_out(n, d, 500)
        rp = f"{A}/a17/raw_vendor_{n}_{v}.npz"
        np.savez(rp, y=y, mode=v)
        m, m50 = coco(n, rp)
        rows.append(dict(network=n, build=f"vendor QNN HTP {v}" + (" (A15 32-sample calib)" if v == "w8a8" else ""),
                         metric="COCO mAP@0.5:0.95 (500, A11)", value=round(m, 2), bar=f">= {bar:.2f}", passes=m >= bar,
                         latency_ms=lat.get((n, f"htp_{v}")), note=f"mAP50 {m50:.2f}"))
for n in ["dronet", "dronet_sb", "dronet_sc", "dronet_sd", "dronet_se", "dronet_sf", "dronet_sg"]:
    r = np.load(f"{A}/a17/dronet/ref_{n}.npy")
    y = np.fromfile(f"{A}/a17/dronet/ours_{n}.bin", np.float32).astype(np.float64).reshape(r.shape)
    e = float(np.linalg.norm(y - r) / np.linalg.norm(r))
    rows.append(dict(network=n, build="ours int8 (k3ir dynamic per-row)", metric="pooled rel-L2, 200 IDSIA val", value=round(e, 4),
                     bar="<= 0.05", passes=e <= 0.05, latency_ms=ours_lat(n)[0], note=f"backend {ours_lat(n)[1]}"))
    for v in ("w8a8", "fp16"):
        y = vendor_out(n, f"{OUT}/{n}_{v}", 200).astype(np.float64).reshape(r.shape)
        e = float(np.linalg.norm(y - r) / np.linalg.norm(r))
        rows.append(dict(network=n, build=f"vendor QNN HTP {v}", metric="pooled rel-L2, 200 IDSIA val", value=round(e, 4),
                         bar="<= 0.05", passes=e <= 0.05, latency_ms=lat.get((n, f"htp_{v}")), note=""))
fd = {k: json.load(open(f"{A}/fd_eval/{f}.json"))["metrics"] for k, f in
      (("ours", "int8_ours_kernref"), ("w8a8", "qnn_htp_w8a8_a14cal"), ("fp16", "qnn_htp_fp16"), ("fp32", "fp32_torch"))}
bar = fd["fp32"]["d1"] - 0.02
for k, b, l in (("ours", "ours int8 (k3ir; depthwise fp16)", ours_lat("fastdepth")[0]), ("w8a8", "vendor QNN HTP w8a8 (A14 calib)", 0.631),
                ("fp16", "vendor QNN HTP fp16", 2.272)):
    rows.append(dict(network="fastdepth", build=b, metric="NYU val d1 (654, RoSE protocol)", value=round(fd[k]["d1"], 4),
                     bar=f">= {bar:.4f}", passes=fd[k]["d1"] >= bar, latency_ms=l, note=f"rel {fd[k]['rel']:.4f}"))
mlp = {"mlp_control": (3.43e-6, 1e-6), "mlp_control_sd": (3.43e-6, 1e-6), "mlp_control_sa": (0.0027, 0.0035), "mlp_control_sf": (0.0119, 0.0103)}
for n, (h, p) in mlp.items():
    rows.append(dict(network=n, build="ours " + ("fp32 (A13a)" if n in ("mlp_control", "mlp_control_sd") else "int8 (k3ir, A11 bank)"),
                     metric="held-8 mean rel-L2 / pooled-1600 rel-L2", value=f"{h:.2g} / {p:.2g}", bar="<= 0.05 / <= 0.05",
                     passes=h <= 0.05 and p <= 0.05, latency_ms=ours_lat(n)[0], note=f"backend {ours_lat(n)[1]}"))
    if n != "mlp_control_sa":
        rows.append(dict(network=n, build="vendor ORT CPU fp32 (A7 selection)", metric="(fp32 build)", value="fp32", bar="<= 0.05 / <= 0.05",
                         passes=True, latency_ms="", note="A7 build is fp32: passes by construction"))
w = csv.DictWriter(open(f"{A}/results/a17_accuracy_table.csv", "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# vendor selection under A17: fastest passing QNN HTP build (ORT fp32 for the MLPs as A7)
vs = []
for n in sorted({r["network"] for r in rows}):
    c = [r for r in rows if r["network"] == n and r["build"].startswith("vendor") and r["passes"] and r["latency_ms"] not in ("", None)]
    pick = min(c, key=lambda r: float(r["latency_ms"]))["build"] if c else ("vendor ORT CPU fp32" if n.startswith("mlp") else "none")
    vs.append(dict(network=n, a7_selected=json.load(open(f"{A7}/selection.json")).get(n, {}).get("selected", ""),
                   a15_selected=a15.get(n, {}).get("new_selected", ""), a17_selected=pick))
w = csv.DictWriter(open(f"{A}/results/a17_vendor_selection.csv", "w", newline=""), fieldnames=list(vs[0])); w.writeheader(); w.writerows(vs)
for r in rows:
    print(f"{r['network']:15s} {r['build'][:38]:38s} {str(r['value']):18s} {r['bar']:12s} {'PASS' if r['passes'] else 'FAIL'} {r['latency_ms']}")
for v in vs:
    print("SEL", v)
