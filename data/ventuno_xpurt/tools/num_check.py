"""num_check.py RESDIR TAG : walker dumps (RESDIR/TAGd.<model>.out) vs ORT fp32 on garden (same inputs)."""
import sys, numpy as np, onnxruntime as ort
R, T = sys.argv[1], sys.argv[2]
V = "/scratch/dima/ventuno/models"
K = "/scratch2/dima/k3_mmrt/board/up/dlm"
def sess(p): return ort.InferenceSession(p, providers=["CPUExecutionProvider"])
def ld(m): 
    try: return np.fromfile(f"{R}/{T}d.{m}.out", np.float32)
    except FileNotFoundError: return None
out = {}
# student: DDPM on window 0 (k3ir ddpm glue arithmetic)
s = sess(f"{V}/dlm/dlm.onnx")
win = np.fromfile(f"{K}/win_5.bin", np.float32); sch = np.fromfile(f"{K}/sched_5.bin", np.float64).reshape(-1, 6)
temb = np.fromfile(f"{K}/temb.bin", np.float32)
names = [i.name for i in s.get_inputs()]; shp = {i.name: i.shape for i in s.get_inputs()}
nc, n = int(np.prod(shp["cond"])), int(np.prod(shp["x"])); ne = int(np.prod(shp["temb"]))
x = win[nc:nc + n].copy(); cond = win[:nc]
for st, cc in enumerate(sch):
    eps = s.run(None, {"x": x.reshape(shp["x"]), "temb": temb[int(cc[0]) * ne:(int(cc[0]) + 1) * ne].reshape(shp["temb"]),
                       "cond": cond.reshape(shp["cond"])})[0].ravel()
    x0 = np.clip((x - np.float32(cc[1]) * eps) / np.float32(cc[2]), -1, 1)
    mm = np.float32(cc[3]) * x0 + np.float32(cc[4]) * x
    if cc[5] > 0: mm = mm + np.float32(cc[5]) * win[nc + n + st * n: nc + n + (st + 1) * n]
    x = mm.astype(np.float32)
for m in ("loco@H", "loco@B"):
    y = ld(m)
    if y is not None: print(f"NUM {m} max_abs_err {np.abs(y - x).max():.4f} (|x| max {np.abs(x).max():.3f})")
def lat(model, lst):
    feed = {}
    for tok in open(f"{V}/{model}/{lst}").read().split():
        k, p = tok.split(":="); feed[k] = np.fromfile(p.replace("/home/arduino/vq", "/scratch/dima/ventuno"), np.float32)
    return feed
for model, onnxf, key in (("clip", "clip/clip.onnx", "clip@H"), ("da2", "da2/da2.onnx", "da2@H"),
                          ("vipl_mul", "vipl_mul/vipl_mul.onnx", "vipl@H")):
    for k2 in [key, key.replace("@H","s@H"), key.replace("@H","t@H"), key.replace("@H","4@H")]:
        y = ld(k2)
        if y is None: continue
        s = sess(f"{V}/{onnxf}"); feed = lat(model, "lat_list.txt" if model != "x" else "")
        feed = {i.name: feed[i.name].reshape(i.shape) for i in s.get_inputs()}
        ref = np.concatenate([o.ravel() for o in s.run(None, feed)])
        if y.size != ref.size: print("NUM", k2, "size", y.size, ref.size); continue
        msg = f"max_abs_err {np.abs(y - ref).max():.4f} |ref| max {np.abs(ref).max():.3f}"
        if model == "clip": msg += f" IoU {((y > 0) & (ref > 0)).sum() / max(1, ((y > 0) | (ref > 0)).sum()):.4f}"
        if model == "da2": msg += f" abs_rel {np.mean(np.abs(y - ref) / np.maximum(np.abs(ref), 1e-6)):.4f}"
        print("NUM", k2, msg)
