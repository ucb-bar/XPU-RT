#!/usr/bin/env python3
"""A7 legged accuracy vs the fp32 PyTorch reference: rel-L2 (all outputs of the set, concatenated; mean over records)
and max abs error, plus the task metric our builds were judged on:
  clip mask IoU (logits > 0); da2 abs-rel (mean over frames); vipl waypoint error mean (m);
  dlm idx8 max error median (action units, err.py); svla first-10 max error median, PILOT units (chunk_summary.py).
  legged_metrics.py <net> <outputs .bin (float32)>   -> json line"""
import json, sys
import numpy as np
D = "/scratch2/dima/vsros_sweep/a7_riscv/legged/data"

def evaluate(net, y):
    y = np.asarray(y, np.float32).ravel()
    if net == "vipl":
        z = np.load(f"{D}/vipl.ref.npz"); ref = np.concatenate([z["kp"].reshape(-1, 15), z["fear"].reshape(-1, 1)], 1)
    elif net == "dlm":
        ref = np.fromfile(f"{D}/dlm.ref_5.bin", np.float32).reshape(-1, 192)
    elif net == "svla":
        ref = np.load(f"{D}/svla.ref.npy").reshape(-1, 1600)
    else:
        ref = np.load(f"{D}/{net}.ref.npy").reshape(-1, np.load(f"{D}/{net}.ref.npy").shape[-1])
    if y.size != ref.size:
        return dict(status=f"FAILED size {y.size} != {ref.size}")
    y = y.reshape(ref.shape).astype(np.float64); r = ref.astype(np.float64)
    rl = np.linalg.norm(y - r, axis=1) / np.maximum(np.linalg.norm(r, axis=1), 1e-30)
    out = dict(status="ok", n=int(len(r)), rel_l2_mean=float(rl.mean()), rel_l2_max=float(rl.max()),
               max_abs=float(np.abs(y - r).max()), nan=bool(not np.isfinite(y).all()))
    if net == "clip":
        a, b = y > 0, r > 0; out["task"] = "mask_iou"; out["task_val"] = float((a & b).sum() / max((a | b).sum(), 1))
    elif net == "da2":
        rel = np.abs(y - r) / np.maximum(np.abs(r), 1e-6); out["task"] = "absrel"; out["task_val"] = float(rel.mean(1).mean())
    elif net == "vipl":
        e = np.linalg.norm(y[:, :15].reshape(-1, 5, 3) - r[:, :15].reshape(-1, 5, 3), axis=-1)
        out["task"] = "wp_err_mean_m"; out["task_val"] = float(e.mean(1).mean()); out["wp_err_max_m"] = float(e.max())
    elif net == "dlm":
        nm = json.load(open(f"{D}/dlm.norm.json")); sc, off = np.array(nm["a_scale"]), np.array(nm["a_off"])
        ua, ur = (y.reshape(-1, 16, 12) - off) / sc, (r.reshape(-1, 16, 12) - off) / sc
        e8 = np.abs(ua - ur)[:, 8]; out["task"] = "idx8_maxerr_median"; out["task_val"] = float(np.median(e8.max(1)))
    elif net == "svla":
        asd = np.array(json.load(open(f"{D}/svla.stats.json"))["action_std"])
        dd = np.abs(y.reshape(-1, 50, 32)[:, :, :4] - r.reshape(-1, 50, 32)[:, :, :4]) * asd
        e10 = dd[:, :10].max(1); out["task"] = "first10_maxerr_median_pilot"; out["task_val"] = np.median(e10, 0).round(5).tolist()
        out["task_val_max"] = float(np.median(e10, 0).max())
    return out

if __name__ == "__main__":
    print(json.dumps(evaluate(sys.argv[1], np.fromfile(sys.argv[2], np.float32))))
