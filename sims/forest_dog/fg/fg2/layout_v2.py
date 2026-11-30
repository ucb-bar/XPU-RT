"""forest_ground_v2 layouts: the forest2 photoreal layout of a seed with the trail corridor cleared for a ground robot.

make_layout_v2(seed, split) = fpr.layout.make_layout(seed, split) (unchanged generator, same seed -> same trail,
terrain, objects, materials; the train / val / test split by seed is unchanged), then the clearance rule (C):

  No rendered surface of a RIGID object (classes.py) whose height above the local terrain is in BAND (0.10-0.50 m) may
  lie closer than D_CLEAR (0.40 m) horizontally to the main-trail centreline.

An offending object is translated outward, along the direction from its nearest centreline point to its base point
(perpendicular to the trail there), in MOVE_STEP (0.05 m) steps until it complies (its z is re-evaluated on the
terrain); if more than MOVE_MAX (3.0 m) would be needed it is removed. Objects are processed in layout order, the
rule is deterministic (no random draws), every move / removal is recorded in lay["ground_v2"]. Soft objects are
never moved. Cached as JSON in cache/layouts_v2/<split>_<seed>.json.
"""
import copy, hashlib, json, math, os
import numpy as np
from scipy.spatial import cKDTree

from .common import BAND, CACHE, D_CLEAR, END_EXT, MOVE_MAX, MOVE_STEP, VERSION, fpr_path
from . import classes as CL
from . import samples as SM

LAY_DIR = os.path.join(CACHE, "layouts_v2")


def split_of(seed):
    if 10000 <= seed < 12000:
        return "train"
    if 20000 <= seed < 21000:
        return "val"
    return "test"


class Centre:
    """dense main-trail centreline for horizontal distance queries"""

    def __init__(self, lay, step=0.02):
        x, y, s = np.asarray(lay["trail"]["x"]), np.asarray(lay["trail"]["y"]), np.asarray(lay["trail"]["s"])
        ss = np.arange(0, s[-1] + 1e-9, step)
        xy = np.stack([np.interp(ss, s, x), np.interp(ss, s, y)], 1)
        # A2: the centreline extended END_EXT m past the trail end along the end tangent (the planner looks
        # V T + stop margin ahead and extrapolates the path the same way, swnav planner.Path.point)
        t = xy[-1] - xy[-5]; t /= np.linalg.norm(t)
        e = np.arange(step, END_EXT + 1e-9, step)
        self.xy = np.concatenate([xy, xy[-1] + e[:, None] * t[None]])
        self.kd = cKDTree(self.xy)

    def dist(self, P):
        d, k = self.kd.query(P[:, :2])
        return d, k


class TrailGrid:
    """bilinear 5 cm grids over the trail's bounding box + 14 m: terrain height (geom.height) and horizontal distance
    to the main-trail centreline (Centre). Interpolation error of both < 1 mm (smooth fields; the distance has its
    kink on the centreline, where the error is <= 2.5 cm and irrelevant for the 0.40 m rule). Outside the box the exact
    functions are used."""

    def __init__(self, geom, C, res=0.05, pad=14.0):
        xy = np.asarray(geom.tr.xy)
        self.x0, self.y0 = xy.min(0) - pad
        x1, y1 = xy.max(0) + pad
        self.res = res
        gx = np.arange(self.x0, x1 + res, res); gy = np.arange(self.y0, y1 + res, res)
        self.nx, self.ny = len(gx), len(gy)
        X, Y = np.meshgrid(gx, gy)
        self.H = geom.height(X, Y).astype(np.float64)
        self.D = C.kd.query(np.stack([X.ravel(), Y.ravel()], 1))[0].reshape(X.shape)
        self.geom, self.C = geom, C

    def _interp(self, A, x, y, exact):
        fx = (x - self.x0) / self.res; fy = (y - self.y0) / self.res
        j = np.floor(fx).astype(np.int64); i = np.floor(fy).astype(np.int64)
        ok = (j >= 0) & (i >= 0) & (j < self.nx - 1) & (i < self.ny - 1)
        jc = np.clip(j, 0, self.nx - 2); ic = np.clip(i, 0, self.ny - 2)
        ax = fx - jc; ay = fy - ic
        v = (A[ic, jc] * (1 - ax) * (1 - ay) + A[ic, jc + 1] * ax * (1 - ay) + A[ic + 1, jc] * (1 - ax) * ay
             + A[ic + 1, jc + 1] * ax * ay)
        if not ok.all():
            v = np.where(ok, v, 0.0)
            v[~ok] = exact(x[~ok], y[~ok])
        return v

    def height(self, x, y):
        x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
        return self._interp(self.H, x, y, self.geom.height)

    def cdist(self, x, y):
        x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
        return self._interp(self.D, x, y, lambda a, b: self.C.kd.query(np.stack([a, b], 1))[0])


_TG = {}


def trail_grid(lay):
    """TrailGrid of a layout (cached per seed / split; terrain and trail are those of the unchanged base layout)."""
    k = (lay["split"], lay["seed"])
    if k not in _TG:
        fpr_path()
        from fpr.layout import LayoutGeom
        _TG.clear()
        _TG[k] = TrailGrid(LayoutGeom(lay), Centre(lay))
    return _TG[k]


def band_samples(ob, geom):
    """world samples of object ob whose height above the local terrain is in BAND."""
    return SM.world_band(ob, geom, BAND[0], BAND[1])


def _violation(ob, TG, C, reach_cap):
    """min horizontal distance (m) of ob's band samples to the centreline (inf if none / far); TG: TrailGrid.
    Samples within 0.1 m of reach_cap by the grid are re-measured exactly."""
    d0, _ = C.dist(np.array([[ob["x"], ob["y"]]]))
    if d0[0] - SM.reach(ob) > reach_cap:
        return math.inf
    X = band_samples(ob, TG)
    if not len(X):
        return math.inf
    dg = TG.cdist(X[:, 0], X[:, 1])
    near = dg < reach_cap + 0.1
    if not near.any():
        return float(dg.min())
    d, _ = C.dist(X[near])
    return float(d.min())


def make_layout_v2(seed, split=None, use_cache=True):
    split = split or split_of(seed)
    f = os.path.join(LAY_DIR, f"{split}_{seed}.json")
    if use_cache and os.path.exists(f):
        return json.load(open(f))
    fpr_path()
    from fpr.layout import make_layout, LayoutGeom
    base = make_layout(seed, split=split)
    lay = copy.deepcopy(base)
    geom = LayoutGeom(lay)                          # terrain / trail only depend on the unchanged trail + noise
    TG = trail_grid(lay)
    C = TG.C
    objs = lay["objects"]
    obs_by_i = {o["i"]: o for o in lay["obstacles"]}
    moves, removed = [], []
    for i, ob in enumerate(objs):
        if CL.obj_class(ob["kind"], ob["id"], ob["scale"]) != "rigid":
            continue
        dmin = _violation(ob, TG, C, D_CLEAR + 0.05)
        if dmin >= D_CLEAR:
            continue
        _, k = C.dist(np.array([[ob["x"], ob["y"]]]))
        cx, cy = C.xy[int(k[0])]
        v = np.array([ob["x"] - cx, ob["y"] - cy])
        nv = np.linalg.norm(v)
        if nv < 1e-6:                               # base on the centreline: move to the left normal
            j = min(int(k[0]), len(C.xy) - 2)
            t = C.xy[j + 1] - C.xy[j]; t /= np.linalg.norm(t) + 1e-12
            v = np.array([-t[1], t[0]])
        else:
            v = v / nv
        x0, y0, z0 = ob["x"], ob["y"], ob["z"]
        ok = False
        nst = int(round(MOVE_MAX / MOVE_STEP))
        for st in range(1, nst + 1):
            dx, dy = v * st * MOVE_STEP
            ob["x"] = round(float(x0 + dx), 3); ob["y"] = round(float(y0 + dy), 3)
            ob["z"] = round(float(geom.height(np.array([ob["x"]]), np.array([ob["y"]]))[0]), 3)
            if _violation(ob, TG, C, D_CLEAR + 0.05) >= D_CLEAR:
                ok = True
                break
        rec = dict(i=i, id=ob["id"], kind=ob["kind"], from_xyz=[x0, y0, z0], d_before=round(dmin, 3))
        if ok:
            rec.update(to_xyz=[ob["x"], ob["y"], ob["z"]], moved_m=round(st * MOVE_STEP, 3))
            moves.append(rec)
            if i in obs_by_i:
                obs_by_i[i].update(x=ob["x"], y=ob["y"], z=ob["z"])
        else:
            ob["x"], ob["y"], ob["z"] = x0, y0, z0
            removed.append(rec)
    if removed:                                     # drop removed objects and re-index the obstacle entries
        gone = {r["i"] for r in removed}
        new_idx, keep = {}, []
        for i, ob in enumerate(objs):
            if i not in gone:
                new_idx[i] = len(keep); keep.append(ob)
        lay["objects"] = keep
        lay["obstacles"] = [dict(o, i=new_idx[o["i"]]) for o in lay["obstacles"] if o["i"] not in gone]
        lay["counts"] = {k: sum(1 for o in keep if o["kind"] == k) for k in sorted(set(o["kind"] for o in keep))}
    # final check (every rigid object complies)
    worst = math.inf
    for ob in lay["objects"]:
        if CL.obj_class(ob["kind"], ob["id"], ob["scale"]) == "rigid":
            worst = min(worst, _violation(ob, TG, C, D_CLEAR + 0.05))
    base_md5 = hashlib.md5(json.dumps(base, sort_keys=True).encode()).hexdigest()
    lay["ground_v2"] = dict(version=VERSION, base_md5=base_md5, band=list(BAND), d_clear=D_CLEAR, end_ext=END_EXT, move_step=MOVE_STEP,
                            move_max=MOVE_MAX, moves=moves, removed=removed, n_moved=len(moves), n_removed=len(removed),
                            min_corridor_dist=None if math.isinf(worst) else round(worst, 3))
    os.makedirs(LAY_DIR, exist_ok=True)
    json.dump(lay, open(f, "w"))
    return lay


def layout_md5(lay):
    return hashlib.md5(json.dumps(lay, sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    import sys, time
    for a in sys.argv[1:]:
        sd = int(a); t = time.time()
        L = make_layout_v2(sd, use_cache=False)
        g = L["ground_v2"]
        print(sd, f"{time.time() - t:.0f}s moved {g['n_moved']} removed {g['n_removed']} min_dist {g['min_corridor_dist']}",
              [(m["kind"], m["d_before"], m.get("moved_m")) for m in g["moves"] + g["removed"]], flush=True)
