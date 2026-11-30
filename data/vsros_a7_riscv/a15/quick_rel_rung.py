"""A15 / A7 threshold base: rel-L2 of a11_yolo's F1 (chunk-scale fix) IR walks vs fp32 PyTorch on A8's 8 held-out COCO
inputs of that rung (a8_recal/acc/<rung>.new.npz). Adapted from a11_yolo/scripts/quick_rel.py (no fp16 ops).
  python -I quick_rel_rung.py <rung>"""
import os, sys
sys.path.insert(0, "/scratch2/dima/vsros_sweep/a11_yolo/scripts")
import numpy as np, mbwalk, json
m = sys.argv[1]
ir = mbwalk.IR(f"/scratch2/dima/vsros_sweep/a11_yolo/build/{m}_chunkalias")
W = mbwalk.Walker(ir, fp16_ops=[], fp32_weights=None)
a8 = np.load(f"/scratch2/dima/vsros_sweep/a8_recal/acc/{m}.new.npz")
r = []
for h, ref in zip(a8["held"], a8["refs"]):
    y = W.outputs(W.walk(h)).reshape(-1); ref = ref.reshape(-1)
    r.append((np.linalg.norm(y - ref) / np.linalg.norm(ref), np.abs(y - ref).max()))
r = np.array(r)
print(json.dumps({"model": m, "rel_l2_mean": float(r[:, 0].mean()), "max_abs": float(r[:, 1].max())}))
