"""A21 DroNet task metrics on the labelled IDSIA held-out set: steering RMSE and explained variance (EVA) of the steering
output against the camera-derived targets, for fp32 and a build; bars RMSE <= 1.05 x fp32, EVA >= fp32 - 0.02.
Collision metrics: not defined (no collision labels in IDSIA; the collision head was never trained). rel-L2 vs fp32 of
the [steer, collision] output reported as a diagnostic.
  score.py <build outputs .npy [N,2]> [<fp32 outputs .npy>]"""
import json, sys
import numpy as np
A = "/scratch2/dima/vsros_sweep/a7_riscv/a21"
y = np.load(f"{A}/idsia_val112_y.npy").astype(np.float64)
F = np.load(sys.argv[2] if len(sys.argv) > 2 else f"{A}/fp32.npy").astype(np.float64)
B = np.load(sys.argv[1]).astype(np.float64)
bad = json.load(open(f"{A}/idsia_val112.json"))["bad"]          # unreadable JPEG(s): excluded from every metric
keep = np.ones(len(y), bool); keep[bad] = False; y, F, B = y[keep], F[keep], B[keep]
def m(o):
    s = o[:, 0]; r = float(np.sqrt(np.mean((s - y) ** 2))); eva = float(1 - np.var(y - s) / np.var(y)); return r, eva
rf, ef = m(F); rb, eb = m(B)
out = dict(build=sys.argv[1].rsplit("/", 1)[-1], n=int(len(y)), excluded=bad, rmse=rb, eva=eb, fp32_rmse=rf, fp32_eva=ef,
           rmse_bar=1.05 * rf, eva_bar=ef - 0.02, rel_l2_vs_fp32=float(np.linalg.norm(B - F) / np.linalg.norm(F)),
           nan=bool(not np.isfinite(B).all()))
out["passed"] = bool(rb <= 1.05 * rf and eb >= ef - 0.02 and not out["nan"])
print(json.dumps(out))
