"""Rendered-mesh collision geometry for a photoreal layout (C167 hitbox audit).

Per asset: surface samples of the rendered meshes (extract_meshes.py; cut-out alpha applied, ~7 mm spacing,
5 mm voxel dedupe) in the asset frame, in one cKDTree per asset id shared by every placement. A world point is
mapped into each nearby placement's asset frame (inverse of usd_build.build_scene: translate (x, y, z - 0.02),
rotateZ(yaw), scale; NVIDIA assets also shift by the catalog base) and queried there; distances scale back by the
placement scale (uniform). Accuracy: sample spacing ~7 mm -> distance error up to ~5 mm (over-estimate only).

MeshColl(layout).dist(p, cap) -> (d_min, obstacle id or None): distance from world point p to the nearest rendered
surface sample of any obstacle (inf/None if nothing within cap).
"""
import json, math, os
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
MESHES = os.environ.get("HB_MESHES", os.path.join(HERE, "meshes"))
CAT = os.environ.get("RB_FOREST_CATALOG", os.path.join(os.environ.get("RB_FOREST_ASSETS", "/scratch2/dima/forest_photoreal/assets"), "catalog.json"))

_TREES = {}


def asset_tree(aid):
    if aid not in _TREES:
        f = os.path.join(MESHES, f"{aid}.npz")
        if not os.path.exists(f):
            _TREES[aid] = None
        else:
            d = np.load(f)
            P = d["pts"].astype(np.float64)
            if not len(P):
                _TREES[aid] = None
            else:
                _TREES[aid] = dict(tree=cKDTree(P), base=np.array(d["base"], np.float64),
                                   rxy=float(np.hypot(P[:, 0] - d["base"][0], P[:, 1] - d["base"][1]).max()),
                                   zmin=float(P[:, 2].min()), zmax=float(P[:, 2].max()), n=len(P))
    return _TREES[aid]


class MeshColl:
    def __init__(self, lay):
        self.lay = lay
        objs = lay["objects"]
        rows = []
        for o in lay["obstacles"]:
            ob = objs[o["i"]]
            t = asset_tree(o["id"])
            if t is None:
                continue
            rows.append((o["id"], ob["x"], ob["y"], ob["z"], ob["yaw"], ob["scale"], t["rxy"] * ob["scale"],
                         ob["z"] - 0.02 + t["zmin"] * ob["scale"], ob["z"] - 0.02 + t["zmax"] * ob["scale"]))
        self.ids = [r[0] for r in rows]
        A = np.array([r[1:] for r in rows], np.float64) if rows else np.zeros((0, 8))
        self.x, self.y, self.z, self.yaw, self.sc, self.rxy, self.z0, self.z1 = A.T
        self.missing = sorted({o["id"] for o in lay["obstacles"] if asset_tree(o["id"]) is None})

    def candidates(self, p, cap):
        x, y, z = p
        d = np.hypot(self.x - x, self.y - y)
        return np.nonzero((d < self.rxy + cap) & (z > self.z0 - cap) & (z < self.z1 + cap))[0]

    def dist(self, p, cap=0.5, all_hits=False):
        """min distance (m) from p to rendered obstacle surface within cap; (inf, None) if none."""
        p = np.asarray(p, np.float64)
        best, bid, out = math.inf, None, []
        for k in self.candidates(p, cap):
            t = _TREES[self.ids[k]]
            c, s = math.cos(self.yaw[k]), math.sin(self.yaw[k])
            dx, dy, dz = p[0] - self.x[k], p[1] - self.y[k], p[2] - (self.z[k] - 0.02)
            q = np.array([(c * dx + s * dy), (-s * dx + c * dy), dz]) / self.sc[k]
            q[:2] += t["base"]
            dd, _ = t["tree"].query(q, distance_upper_bound=cap / self.sc[k])
            if np.isfinite(dd):
                dw = dd * self.sc[k]
                out.append((dw, self.ids[k], int(k)))
                if dw < best:
                    best, bid = dw, self.ids[k]
        return (best, bid, out) if all_hits else (best, bid)

    def points_near(self, p, r):
        """world-frame surface samples within r of p (for plots/overlays)."""
        p = np.asarray(p, np.float64)
        res = []
        for k in self.candidates(p, r):
            t = _TREES[self.ids[k]]
            c, s = math.cos(self.yaw[k]), math.sin(self.yaw[k])
            dx, dy, dz = p[0] - self.x[k], p[1] - self.y[k], p[2] - (self.z[k] - 0.02)
            q = np.array([(c * dx + s * dy), (-s * dx + c * dy), dz]) / self.sc[k]
            q[:2] += t["base"]
            idx = t["tree"].query_ball_point(q, r / self.sc[k])
            if idx:
                L = t["tree"].data[idx].copy()
                L[:, :2] -= t["base"]
                L *= self.sc[k]
                W = np.stack([c * L[:, 0] - s * L[:, 1] + self.x[k], s * L[:, 0] + c * L[:, 1] + self.y[k],
                              L[:, 2] + self.z[k] - 0.02], 1)
                res.append((self.ids[k], W))
        return res
