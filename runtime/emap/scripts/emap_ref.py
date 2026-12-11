"""Host reference for runtime/emap: the controller's torch MiniMap (loco_hybrid studies emap.py, run on the CPU) does the
fusion (points -> cells, per-cell max height / min measurement variance, variance-weighted fusion, map scroll); this
file adds the post-fusion stages exactly as the C / OpenCL port defines them:
  valid  = var < 0.5
  fill   = invalid cell <- nearest valid cell within fill_r cells (offset table sorted by (d^2, dy, dx)), else fallback
  fmax   = max filter of the filled map, k_fill = max(round(0.20 / res) | 1, 3)   (dial_go1._maps 'filled')
  cost   = max(edge, 2 * hole): edge = max - min over k_edge = max(round(0.06 / res) | 1, 3) > 0.04,
           hole = filled < fmax - 0.15                                             (dial_go1._maps 'cost')
Window ops clamp at the border (= dial_go1._pool SAME padding with +-inf init).
Also: Mini's own EDT fill (emap.fill_invalid) for the accuracy comparison against ground truth.
  python emap_ref.py FRAMES.bin N RES OUT.npz [--every 5]"""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import sys, os, struct, argparse
sys.path.insert(0, os.environ.get("LH_STUDY", f"{STUDY_ROOT}/loco_hybrid/ctrl/rbtrain/studies/loco_hybrid"))
import numpy as np, torch
import emap as EM

def read_frames(path):
    b = open(path, "rb").read(); assert b[:4] == b"EMF1"
    W, H, n, fovy = struct.unpack("<iiif", b[4:20]); off = 20; fr = []
    for _ in range(n):
        hdr = np.frombuffer(b, np.float32, 16, off); off += 64
        d = np.frombuffer(b, np.float32, W * H, off).reshape(H, W); off += 4 * W * H
        fr.append(dict(base=hdr[0:3], t=hdr[3:6], R=hdr[6:15].reshape(3, 3), fb=float(hdr[15]), depth=d))
    return W, H, fovy, fr

def offsets(r):
    o = [(dy * dy + dx * dx, dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if 0 < dy * dy + dx * dx <= r * r]
    return [(dy, dx) for _, dy, dx in sorted(o)]

def ksizes(res):
    return max(int(round(0.20 / res)) | 1, 3), max(int(round(0.06 / res)) | 1, 3)

def pool(x, k, f):
    n = x.shape[0]; h = k // 2; out = x.copy()
    for dy in range(-h, h + 1):
        for dx in range(-h, h + 1):
            ys = np.clip(np.arange(n) + dy, 0, n - 1); xs = np.clip(np.arange(n) + dx, 0, n - 1)
            out = f(out, x[np.ix_(ys, xs)])
    return out

def post(h, var, fb, res, fill_r):
    n = h.shape[0]; valid = var < 0.5; filled = h.copy()
    offs = offsets(fill_r)
    for iy, ix in zip(*np.nonzero(~valid)):
        v = fb
        for dy, dx in offs:
            y, x = iy + dy, ix + dx
            if 0 <= y < n and 0 <= x < n and valid[y, x]: v = h[y, x]; break
        filled[iy, ix] = v
    filled = filled.astype(np.float32)
    kf, ke = ksizes(res)
    fmax = pool(filled, kf, np.maximum)
    edge = (pool(filled, ke, np.maximum) - pool(filled, ke, np.minimum)) > np.float32(0.04)
    hole = filled < fmax - np.float32(0.15)
    cost = np.maximum(edge.astype(np.float32), 2.0 * hole.astype(np.float32))
    return valid, filled, fmax, cost

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("frames"); ap.add_argument("n", type=int); ap.add_argument("res", type=float)
    ap.add_argument("out"); ap.add_argument("--every", type=int, default=5); ap.add_argument("--fill_r", type=int, default=6)
    a = ap.parse_args()
    W, H, fovy, fr = read_frames(a.frames)
    m = EM.MiniMap(res=a.res, length=a.n * a.res, device="cpu"); m.N = a.n
    m.h = torch.zeros(a.n, a.n); m.var = torch.full((a.n, a.n), m.iv)
    keep = {k: [] for k in ["idx", "c", "h", "var", "filled", "fmax", "cost", "edt", "npts"]}
    for i, f in enumerate(fr):
        pts = EM.depth_to_points(f["depth"], fovy)
        m.update(pts, f["R"], f["t"], f["base"])
        if i % a.every == 0 or i == len(fr) - 1:
            h, var = m.h.numpy().copy(), m.var.numpy().copy()
            valid, filled, fmax, cost = post(h, var, f["fb"], a.res, a.fill_r)
            for k, v in dict(idx=i, c=m.c.copy(), h=h, var=var, filled=filled, fmax=fmax, cost=cost, npts=len(pts),
                             edt=EM.fill_invalid(h, valid, f["fb"])).items(): keep[k].append(v)
    np.savez_compressed(a.out, **{k: np.array(v) for k, v in keep.items()}, n=a.n, res=a.res, fill_r=a.fill_r)
    print(a.out, "frames", len(keep["idx"]), "median points", int(np.median(keep["npts"])))
