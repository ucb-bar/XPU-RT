"""Clearance rasters of forest_ground_v2 (rigid classes only, rendered samples, horizontal distance).

raster(lay, band) -> dict(x0, y0, res, C (H, W) float16 metres clipped at CAP, G ground z, M corridor mask)
C[i, j] = horizontal distance from the cell centre to the nearest rendered sample of a RIGID object whose height
above the local terrain lies in `band`. Two bands are used:
  "body"   BAND (0.10-0.50 m): the planner's (Pgt) clearance for the quadruped; the same band as the clearance rule.
  "person" 0.30-1.25 m: where a person needs room (forest2 people used heights 0.3 / 0.75 / 1.25 m).
Field(R) is swnav geo.Field (bilinear lookup, outside = CAP). Cached in cache/raster_v2/<band>_<split>_<seed>.npz.
"""
import math, os
import numpy as np
from scipy.spatial import cKDTree

from .common import BAND, CACHE, RASTER_CAP, RASTER_CORRIDOR, RASTER_RES, fpr_path
from . import classes as CL
from . import samples as SM

BANDS = {"body": BAND, "person": (0.30, 1.25)}


def _compute(lay, band):
    fpr_path()
    from .layout_v2 import trail_grid
    TG = trail_grid(lay)
    geom = TG.geom
    xy = np.asarray(geom.tr.xy)
    x0, y0 = xy.min(0) - RASTER_CORRIDOR - 0.5
    x1, y1 = xy.max(0) + RASTER_CORRIDOR + 0.5
    W = int(math.ceil((x1 - x0) / RASTER_RES)) + 1
    H = int(math.ceil((y1 - y0) / RASTER_RES)) + 1
    gx = x0 + RASTER_RES * np.arange(W); gy = y0 + RASTER_RES * np.arange(H)
    X, Y = np.meshgrid(gx, gy)
    dtr, _ = cKDTree(xy).query(np.stack([X.ravel(), Y.ravel()], 1))
    M = (dtr < RASTER_CORRIDOR).reshape(H, W)
    idx = np.nonzero(M.ravel())[0]
    G = np.zeros((H, W), np.float32)
    G.ravel()[idx] = geom.height(X.ravel()[idx], Y.ravel()[idx])
    pts = []
    for ob in lay["objects"]:
        if CL.obj_class(ob["kind"], ob["id"], ob["scale"]) != "rigid":
            continue
        r = SM.reach(ob)
        if (ob["x"] + r < x0 - RASTER_CAP or ob["x"] - r > x1 + RASTER_CAP or ob["y"] + r < y0 - RASTER_CAP
                or ob["y"] - r > y1 + RASTER_CAP):
            continue
        S = SM.world_band(ob, TG, band[0], band[1])
        if len(S):
            # 2-D dedupe on a 1 cm grid keeps the tree small without moving the distances by more than 7 mm
            k = np.unique(np.floor(S[:, :2] / 0.01).astype(np.int64), axis=0)
            pts.append((k + 0.5) * 0.01)
    C = np.full((H, W), RASTER_CAP, np.float32)
    if pts:
        P = np.concatenate(pts)
        d, _ = cKDTree(P).query(np.stack([X.ravel()[idx], Y.ravel()[idx]], 1), distance_upper_bound=RASTER_CAP)
        C.ravel()[idx] = np.minimum(d, RASTER_CAP)
    return dict(x0=float(x0), y0=float(y0), res=RASTER_RES, C=C.astype(np.float16), G=G, M=M,
                band=np.array(band, np.float64), n_pts=np.int64(sum(len(p) for p in pts)))


def raster(lay, band="body", use_cache=True):
    d = os.path.join(CACHE, "raster_v2"); os.makedirs(d, exist_ok=True)
    f = os.path.join(d, f"{band}_{lay['split']}_{lay['seed']}.npz")
    if use_cache and os.path.exists(f):
        z = np.load(f)
        return dict(x0=float(z["x0"]), y0=float(z["y0"]), res=float(z["res"]), C=z["C"], G=z["G"], M=z["M"])
    R = _compute(lay, BANDS[band])
    np.savez_compressed(f, **R)
    return R


class Field:
    """bilinear lookup (metres; outside the raster = CAP), as swnav geo.Field"""

    def __init__(self, R):
        self.x0, self.y0, self.res = R["x0"], R["y0"], R["res"]
        self.C = R["C"].astype(np.float32); self.G = R["G"]
        self.H, self.W = self.C.shape

    def __call__(self, x, y):
        x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
        fx = (x - self.x0) / self.res; fy = (y - self.y0) / self.res
        j = np.floor(fx).astype(int); i = np.floor(fy).astype(int)
        ok = (j >= 0) & (i >= 0) & (j < self.W - 1) & (i < self.H - 1)
        j = np.clip(j, 0, self.W - 2); i = np.clip(i, 0, self.H - 2)
        ax = fx - j; ay = fy - i
        C = self.C
        v = (C[i, j] * (1 - ax) * (1 - ay) + C[i, j + 1] * ax * (1 - ay) + C[i + 1, j] * (1 - ax) * ay
             + C[i + 1, j + 1] * ax * ay)
        return np.where(ok, v, RASTER_CAP)
