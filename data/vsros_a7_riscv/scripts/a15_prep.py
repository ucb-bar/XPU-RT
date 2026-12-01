#!/usr/bin/env python3
"""PREDECLARE A15 (Q301) for the A7 vendor arm: per network, the A8/A11/A14 bank (32 calibration + 8 held-out) and the
fp32 PyTorch references on the held-out inputs, in a7bench's data format, plus the threshold base (our int8 build's
rel-L2 on the same held-out inputs).
  a15_prep.py <outdir>    -> <outdir>/<m>.data.npz (calib = calibration sample 0, held [8], refs [8], calib32 [32]),
                             <outdir>/thresholds.json
Banks: dronet* idsia_<s>; yolov8_nano* coco_<s>; mlp_control* a11 real_obs16; fastdepth a14 nyu_224 (trained, 224).
Refs: a8_recal/acc/<m>.new.npz (dronet, yolov8), a11_mlp/acc/<m>.new.npz (mlp), fastdepth computed by export (a15_fd.py).
Threshold base (codegen, the build family of the paired XPU-RT arm): A8 new (dronet), A11 real-calibrated (mlp _sa/_sf),
A15 F1 chunk-scale fix (yolov8, a7_riscv/a15/quick_rel_rung.py on a11_yolo build/*_chunkalias); mlp_control/_sd fp32
(A13a: the vendor arm uses its fp32 variant); fastdepth: no codegen 224 build yet -> floor 0.02. The A9 k3ir rel-L2
(a9_k3/results/accuracy.json int8_nhwc) is recorded as the alternative base."""
import json, os, sys
import numpy as np
O = sys.argv[1]; os.makedirs(O, exist_ok=True)
V = "/scratch2/dima/vsros_sweep"
BANK = {"dronet": "idsia_112", "dronet_se": "idsia_112", "dronet_sb": "idsia_48", "dronet_sc": "idsia_64", "dronet_sd": "idsia_80",
        "dronet_sf": "idsia_128", "dronet_sg": "idsia_144", "yolov8_nano": "coco_160", "yolov8_nano_sc": "coco_128",
        "yolov8_nano_se": "coco_192", "yolov8_nano_sf": "coco_224", "yolov8_nano_sh": "coco_320"}
F1 = {"yolov8_nano": 0.047951500903515534, "yolov8_nano_sc": 0.0522498823456635, "yolov8_nano_se": 0.0532716325340612,
      "yolov8_nano_sf": 0.051239414736256705, "yolov8_nano_sh": 0.04804999944795148}
a9 = json.load(open(f"{V}/a9_k3/results/accuracy.json"))
th = {}
for m, b in BANK.items():
    bank = np.load(f"{V}/a8_recal/inputs/{b}.npz"); acc = np.load(f"{V}/a8_recal/acc/{m}.new.npz")
    assert np.array_equal(acc["held"], bank["held"])
    np.savez(f"{O}/{m}.data.npz", calib=bank["calib"][0], held=bank["held"], refs=acc["refs"].astype(np.float32), calib32=bank["calib"])
    base = F1[m] if m in F1 else json.load(open(f"{V}/a8_recal/acc/{m}.new.json"))["rel_l2_mean"]
    th[m] = dict(bank=b, mb_rel_l2=base, mb_src="A15 F1 fix (codegen)" if m in F1 else "A8 new (codegen, 32)",
                 a9_k3ir_int8_nhwc=a9[m]["int8_nhwc"])
r = np.load(f"{V}/a11_mlp/data/real_obs16.npz")
for m in ("mlp_control", "mlp_control_sa", "mlp_control_sd", "mlp_control_sf"):
    src = "mlp_control" if m == "mlp_control_sd" else m
    acc = np.load(f"{V}/a11_mlp/acc/{src}.new.npz"); assert np.array_equal(acc["held"], r["held"])
    np.savez(f"{O}/{m}.data.npz", calib=r["calib"][0], held=r["held"], refs=acc["refs"].astype(np.float32), calib32=r["calib"])
    if m in ("mlp_control", "mlp_control_sd"):
        th[m] = dict(bank="a11 real_obs16", mb_rel_l2=None, mb_src="A13a: trained mlp_control fp32 on every board; vendor fp32 variant",
                     a9_k3ir_int8_nhwc=a9[m]["int8_nhwc"], fp32_only=True)
    else:
        th[m] = dict(bank="a11 real_obs16", mb_rel_l2=json.load(open(f"{V}/a11_mlp/acc/{m}.new.json"))["rel_l2_mean"],
                     mb_src="A11 real-calibrated (codegen, 32)", a9_k3ir_int8_nhwc=a9[m]["int8_nhwc"])
th["fastdepth"] = dict(bank="a14 nyu_224", mb_rel_l2=None, mb_src="no codegen 224 build: floor 0.02", a9_k3ir_int8_nhwc=None)
json.dump(th, open(f"{O}/thresholds.json", "w"), indent=1)
for m, t in th.items():
    b = t["mb_rel_l2"]; print(m, t["bank"], None if b is None else round(b, 4), "thr", None if b is None else round(max(2 * b, 0.02), 4), "a9", t["a9_k3ir_int8_nhwc"])
