"""forest_ground_v2 obstacle outcome and soft-contact count (rendered samples; classes.py).

TrunkTest(lay).test(p (3,), R (3, 3) body-to-world) -> (rigid_hit: obj index or -1, soft_contact: bool)
  rigid hit  = a rendered sample of a RIGID object inside the Go1 trunk collision box (TRUNK_HALF) inflated by
               TRUNK_INFLATE on every side, at the trunk pose;
  soft       = the same for a SOFT object's samples (ferns, small saplings; counted, never a failure).
Samples kept: height above the local terrain <= ZMAX, objects reaching within CORR of the centreline, 3-D dedupe on a
DEDUPE grid. Cached as cache/trunk_v2/<split>_<seed>.npz.
"""
import os
import numpy as np
from scipy.spatial import cKDTree

from .common import CACHE, TRUNK_HALF, TRUNK_INFLATE, fpr_path
from . import classes as CL
from . import samples as SM
from .layout_v2 import Centre, trail_grid

ZMAX = 0.9          # m above the local terrain: the inflated trunk box stays below this (also on a 0.4 m log)
CORR = 5.6          # m: off-trail ends the episode at 5 m lateral
DEDUPE = 0.02       # m: 3-D dedupe grid (cell centres; shifts a sample by <= 1.7 cm)


def _collect(lay):
    fpr_path()
    from fpr.layout import LayoutGeom
    TG = trail_grid(lay); C = TG.C
    P, I, S = [], [], []
    for i, ob in enumerate(lay["objects"]):
        if ob["kind"] not in CL.RIGID_KINDS and ob["kind"] != "undergrowth":
            continue                                   # groundcover / litter have no samples (not obstacles in forest2)
        d0, _ = C.dist(np.array([[ob["x"], ob["y"]]]))
        if d0[0] - SM.reach(ob) > CORR:
            continue
        X = SM.world_band(ob, TG, -10.0, ZMAX)
        if not len(X):
            continue
        k = np.unique(np.floor(X / DEDUPE).astype(np.int64), axis=0)
        X = (k + 0.5) * DEDUPE
        P.append(X); I.append(np.full(len(X), i, np.int32))
        S.append(np.full(len(X), CL.obj_class(ob["kind"], ob["id"], ob["scale"]) == "rigid"))
    if not P:
        return np.zeros((0, 3)), np.zeros(0, np.int32), np.zeros(0, bool)
    return np.concatenate(P), np.concatenate(I), np.concatenate(S)


class TrunkTest:
    def __init__(self, lay, use_cache=True):
        d = os.path.join(CACHE, "trunk_v2"); os.makedirs(d, exist_ok=True)
        f = os.path.join(d, f"{lay['split']}_{lay['seed']}.npz")
        if use_cache and os.path.exists(f):
            z = np.load(f); P, I, Rg = z["P"], z["I"], z["rigid"]
        else:
            P, I, Rg = _collect(lay)
            np.savez_compressed(f, P=P.astype(np.float32), I=I, rigid=Rg)
        self.P = P.astype(np.float64); self.I = I; self.rigid = Rg
        self.kd = cKDTree(self.P) if len(self.P) else None
        self.half = np.array(TRUNK_HALF) + TRUNK_INFLATE
        self.r = float(np.linalg.norm(self.half))
        self.lay = lay

    def test(self, p, R):
        if self.kd is None:
            return -1, False
        idx = self.kd.query_ball_point(np.asarray(p, float), self.r)
        if not idx:
            return -1, False
        idx = np.asarray(idx)
        Q = (self.P[idx] - np.asarray(p, float)) @ np.asarray(R, float)       # body frame
        inside = np.all(np.abs(Q) <= self.half, axis=1)
        if not inside.any():
            return -1, False
        rg = self.rigid[idx][inside]
        hit = int(self.I[idx][inside][rg][0]) if rg.any() else -1
        return hit, bool((~rg).any())

    def kind_id(self, i):
        o = self.lay["objects"][i]
        return o["kind"], o["id"]
