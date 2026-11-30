"""Rendered-mesh surface samples placed in the env-local world frame (the C167 hitbox-audit model, meshcoll.py).

Per asset: <MESHES>/<id>.npz, pts (n, 3) in the asset frame (metres at object scale 1, cut-out alpha applied, ~7 mm
spacing). A placement (x, y, z, yaw, scale) maps an asset point q to the world as usd_build.build_scene does:
  p_xy = R(yaw) (q_xy - base) scale + (x, y),   p_z = q_z scale + z - 0.02
(checked against a pxr-composed build_scene stage in C167: median 0-4 mm).
"""
import math, os
import numpy as np

from .common import MESHES

_A = {}


def asset(aid):
    """dict(pts sorted by z, z, base, rxy) or None if the asset has no samples."""
    if aid not in _A:
        f = os.path.join(MESHES, f"{aid}.npz")
        if not os.path.exists(f):
            _A[aid] = None
        else:
            d = np.load(f)
            P = d["pts"].astype(np.float64)
            if not len(P):
                _A[aid] = None
            else:
                o = np.argsort(P[:, 2], kind="stable")
                P = P[o]
                base = np.array(d["base"], np.float64)
                _A[aid] = dict(pts=P, z=P[:, 2].copy(), base=base,
                               rxy=float(np.hypot(P[:, 0] - base[0], P[:, 1] - base[1]).max()))
    return _A[aid]


def world(ob, zmax_rel=None, zmin_rel=None):
    """World samples of placed object `ob` (layout objects entry); optional crop on the height above the object's own
    base (q_z * scale), in metres. Returns (n, 3) or an empty array."""
    a = asset(ob["id"])
    if a is None:
        return np.zeros((0, 3))
    sc = float(ob["scale"])
    lo = 0 if zmin_rel is None else int(np.searchsorted(a["z"], zmin_rel / sc, side="left"))
    hi = len(a["z"]) if zmax_rel is None else int(np.searchsorted(a["z"], zmax_rel / sc, side="right"))
    Q = a["pts"][lo:hi]
    if not len(Q):
        return np.zeros((0, 3))
    c, s = math.cos(ob["yaw"]), math.sin(ob["yaw"])
    qx, qy = Q[:, 0] - a["base"][0], Q[:, 1] - a["base"][1]
    X = np.empty_like(Q)
    X[:, 0] = (c * qx - s * qy) * sc + ob["x"]
    X[:, 1] = (s * qx + c * qy) * sc + ob["y"]
    X[:, 2] = Q[:, 2] * sc + ob["z"] - 0.02
    return X


def world_band(ob, geom, lo, hi):
    """world samples of ob whose height above the local terrain (geom.height at the sample) is in [lo, hi]: crop on the
    asset height first, using the terrain range over the object's footprint (0.5 m grid + 0.05 m margin)."""
    r = reach(ob)
    if r <= 0:
        return np.zeros((0, 3))
    g = np.arange(-r, r + 0.5, 0.5)
    GX, GY = np.meshgrid(ob["x"] + g, ob["y"] + g)
    m = GX.ravel() ** 0 > 0
    T = geom.height(GX.ravel()[m], GY.ravel()[m])
    zb = ob["z"] - 0.02
    X = world(ob, zmin_rel=lo + float(T.min()) - zb - 0.1, zmax_rel=hi + float(T.max()) - zb + 0.1)
    if not len(X):
        return X
    h = X[:, 2] - geom.height(X[:, 0], X[:, 1])
    return X[(h >= lo) & (h <= hi)]


def reach(ob):
    """horizontal reach (m) of the placed object's samples from its base point."""
    a = asset(ob["id"])
    return 0.0 if a is None else a["rxy"] * float(ob["scale"])
