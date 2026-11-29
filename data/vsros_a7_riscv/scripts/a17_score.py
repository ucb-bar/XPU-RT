#!/usr/bin/env python3
"""PREDECLARE A17 scoring of build outputs against the absolute per-network bars (fp32 PyTorch references).
  a17_score.py <network> <outputs.npy>     -> one JSON line {metric, value, bar, pass}
dronet*: pooled rel-L2 on 200 IDSIA val (a17/inputs) <= 0.05; mlp*: held-out (first 8 = a11 real held-out) mean rel-L2
<= 0.05 AND pooled rel-L2 on the 1,600 non-calibration observations <= 0.05 (refs: fp32 graph, host ORT, = PyTorch to
1e-7); fastdepth: NYU val 654 d1 at 224 >= fp32 d1 - 0.02 (RoSE fd_common protocol, fd_eval224 preprocessing);
clip: mean mask IoU (logit > 0, i.e. sigmoid 0.5) vs fp32 >= 0.95 on 16 frames; da2: abs-rel vs fp32 depth <= 0.02 on
NYU 654; yolov8*: COCO mAP@0.5:0.95 >= fp32 - 1.0 (A11 pipeline, scored separately by run_map; see a17_map.sh)."""
import json, os, sys
import numpy as np
A = "/scratch2/dima/vsros_sweep/a7_riscv"; I = f"{A}/a17/inputs"
net, outp = sys.argv[1], sys.argv[2]
Y = np.load(outp).astype(np.float64)
r = dict(network=net, out=os.path.basename(outp), nan=bool(not np.isfinite(Y).all()))
if net.startswith("dronet"):
    R = np.load(f"{I}/ref_{net}.npy").astype(np.float64)
    v = float(np.linalg.norm(Y - R) / np.linalg.norm(R)); r.update(metric="pooled rel-L2 (200 IDSIA val)", value=v, bar="<= 0.05", passed=v <= 0.05)
elif net.startswith("mlp_control"):
    R = np.load(f"{A}/a17/mlp_ref_{net}.npy").astype(np.float64)
    h = float(np.mean(np.linalg.norm(Y[:8] - R[:8], axis=1) / np.linalg.norm(R[:8], axis=1)))
    p = float(np.linalg.norm(Y[8:] - R[8:]) / np.linalg.norm(R[8:]))
    r.update(metric="held-out mean rel-L2 / pooled rel-L2 (1600)", value=[h, p], bar="both <= 0.05", passed=h <= 0.05 and p <= 0.05)
elif net == "fastdepth":
    import torch, torch.nn.functional as F
    sys.path.insert(0, "/scratch/dima/rose-infra/RoSE/experiments/fastdepth_int8/scripts")
    import fd_common as C
    _, gt, _ = C.load_val(None)
    up = F.interpolate(torch.from_numpy(Y.reshape(-1, 224, 224).astype(np.float32))[:, None], size=gt.shape[1:], mode="bilinear",
                       align_corners=False)[:, 0].numpy()
    m = C.aggregate([C.per_image(q, g) for q, g in zip(up, gt)])
    FP32_D1 = 0.7836402103129096
    r.update(metric="NYU val654 d1 (rel)", value=[m["d1"], m["rel"]], bar=f">= {FP32_D1 - 0.02:.4f}", passed=m["d1"] >= FP32_D1 - 0.02)
elif net == "clip":
    R = np.load(f"{I}/clip16_ref.npy").astype(np.float64)
    iou = [float(((y > 0) & (g > 0)).sum() / ((y > 0) | (g > 0)).sum()) if ((y > 0) | (g > 0)).any() else 1.0 for y, g in zip(Y, R)]  # empty union = agreement
    v = float(np.mean(iou)); r.update(metric="mean mask IoU vs fp32 (16)", value=v, min=float(min(iou)), bar=">= 0.95", passed=v >= 0.95)
elif net == "da2":
    R = np.load(f"{I}/da2_nyu654_ref.npy", mmap_mode="r")
    ab = [float(np.mean(np.abs(Y[i] - R[i]) / np.maximum(np.abs(R[i]), 1e-6))) for i in range(len(Y))]
    v = float(np.mean(ab)); r.update(metric="abs-rel vs fp32 depth (NYU 654)", value=v, bar="<= 0.02", passed=v <= 0.02)
r["passed"] = bool(r.get("passed")) and not r["nan"]
print(json.dumps(r))
