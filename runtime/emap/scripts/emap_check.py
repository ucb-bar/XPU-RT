"""Compare an emap_bench dump with the host reference (emap_ref.py) and score both against ground truth.
  python emap_check.py DUMP.bin REF.npz COURSE.npz [--json out.json]
Port vs reference, over the dumped frames: centre equal; heights h on cells valid in both (max abs, fraction > 1 mm);
valid-mask disagreement; filled / fmax (max abs, fraction > 1 mm); cost (fraction of cells that differ).
Accuracy (as check_emap.py): RMSE of valid cells vs ground truth in the planner footprint (1.2 m square centred 0.3 m
ahead of the base); for the port's filled map, the reference's filled map and Mini's own EDT-filled map."""
import sys, json, argparse
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("dump"); ap.add_argument("ref"); ap.add_argument("course"); ap.add_argument("--json")
a = ap.parse_args()
R = np.load(a.ref); n = int(R["n"]); res = float(R["res"]); nn = n * n
C = np.load(a.course); gh, gx0, gy0, gres, poses = C["h"], float(C["x0"]), float(C["y0"]), float(C["res"]), C["poses"]
b = open(a.dump, "rb").read(); rec = 8 + 16 + 5 * 4 * nn; k = len(b) // rec
D = []
for i in range(k):
    o = i * rec; idx, npts = np.frombuffer(b, np.int32, 2, o); cx, cy = np.frombuffer(b, np.float64, 2, o + 8)
    pl = np.frombuffer(b, np.float32, 5 * nn, o + 24).reshape(5, n, n)
    D.append(dict(idx=int(idx), c=(cx, cy), h=pl[0], var=pl[1], filled=pl[2], fmax=pl[3], cost=pl[4]))
assert [d["idx"] for d in D] == list(R["idx"]), "frame sets differ"
def gt_grid(c):
    o = (np.arange(n) - (n - 1) / 2) * res; X, Y = np.meshgrid(c[0] + o, c[1] + o)
    i = np.clip(np.round((Y - gy0) / gres).astype(int), 0, gh.shape[0] - 1); j = np.clip(np.round((X - gx0) / gres).astype(int), 0, gh.shape[1] - 1)
    return gh[i, j], X, Y
s = dict(frames=k, n=n, res=res, centre_mismatch=0, h_maxabs=0.0, h_frac_gt1mm=0.0, valid_disagree=0.0, filled_maxabs=0.0,
         filled_frac_gt1mm=0.0, fmax_maxabs=0.0, cost_frac_diff=0.0)
acc = {"port": [], "ref": [], "mini_edt": []}; cnt = 0
for i, d in enumerate(D):
    rc = R["c"][i]
    if abs(rc[0] - d["c"][0]) > 1e-9 or abs(rc[1] - d["c"][1]) > 1e-9: s["centre_mismatch"] += 1
    vr = R["var"][i] < 0.5; vp = d["var"] < 0.5; both = vr & vp
    dh = np.abs(d["h"] - R["h"][i])[both]
    s["h_maxabs"] = max(s["h_maxabs"], float(dh.max()) if dh.size else 0.0); s["h_frac_gt1mm"] += float((dh > 1e-3).mean()) if dh.size else 0.0
    s["valid_disagree"] += float((vr != vp).mean())
    df = np.abs(d["filled"] - R["filled"][i]); s["filled_maxabs"] = max(s["filled_maxabs"], float(df.max())); s["filled_frac_gt1mm"] += float((df > 1e-3).mean())
    s["fmax_maxabs"] = max(s["fmax_maxabs"], float(np.abs(d["fmax"] - R["fmax"][i]).max()))
    s["cost_frac_diff"] += float((d["cost"] != R["cost"][i]).mean())
    if d["idx"] >= 10:      # as check_emap: x > 1.0 m
        g, X, Y = gt_grid(d["c"]); bx, by = poses[d["idx"]][0], poses[d["idx"]][1]
        fp = (np.abs(X - (bx + 0.3)) <= 0.6) & (np.abs(Y - by) <= 0.6)
        for name, grid, ok in (("port", d["filled"], vp), ("ref", R["filled"][i], vr), ("mini_edt", R["edt"][i], vr)):
            m = fp & ok
            acc[name].append(float(np.sqrt(np.mean((grid - g)[m] ** 2))) if m.any() else np.nan)
        acc.setdefault("port_all_fp", []).append(float(np.sqrt(np.mean((d["filled"] - g)[fp] ** 2))))
        acc.setdefault("mini_edt_all_fp", []).append(float(np.sqrt(np.mean((R["edt"][i] - g)[fp] ** 2))))
        acc.setdefault("coverage", []).append(float(vp[fp].mean()))
for key in ("h_frac_gt1mm", "valid_disagree", "filled_frac_gt1mm", "cost_frac_diff"): s[key] /= k
for name, v in acc.items(): s[f"rmse_{name}_cm" if name != "coverage" else "coverage"] = float(np.nanmedian(v)) * (100 if name != "coverage" else 1)
print(json.dumps(s))
if a.json: json.dump(s, open(a.json, "w"), indent=1)
