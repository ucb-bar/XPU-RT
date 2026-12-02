"""Geometric visibility of landmarks from the robot's trunk camera (no renderer).

Camera: the Go1 trunk camera of the harness (cam_pos 0.25, 0, 0.05 in the trunk frame; trunk 0.30 m above the
terrain as kinsim; level, no pitch / roll): 640 x 480, 60.4 deg horizontal FOV, pinhole.
Occluders: rendered surface samples of every layout object (rigid and soft, including the grass samples extracted
for this study) and of the other landmarks, on a 5 cm occupancy grid; the terrain (ray below the terrain height).
For one landmark and one camera pose: its front-facing surface samples (normal towards the camera), subsampled to
<= NPT, inside the image and 0.3-30 m deep, are ray-marched (4 cm steps, stopping 7 cm before the sample); a sample
is visible if no step falls in an occupied voxel (the landmark's own voxels excluded) or below the terrain.
  vis_frac  = visible / front-facing in-image samples
  area_px   = vis_frac x area (px^2) of the convex hull of the front-facing in-image samples
  in_view   = area_px >= 100 px^2 and >= 5 visible samples (about a 10 x 10 px patch)
  readable  = area_px >= 400 px^2 (about 20 x 20 px)
"""
import math
import numpy as np

from fg2 import samples as SM
from . import props as PR

W, H = 640, 480
HFOV = 2 * math.atan(20.955 / 36.0)
FX = (W / 2) / math.tan(HFOV / 2)
CAM_FWD, CAM_UP, Z_TRUNK = 0.25, 0.05, 0.30
VOX = 0.05
NPT = 160
IN_VIEW_PX, READ_PX = 100.0, 400.0
OFF = 1 << 20


def _key(I):
    return ((I[:, 0] + OFF) << 42) | ((I[:, 1] + OFF) << 21) | (I[:, 2] + OFF)


class Occ:
    def __init__(self, lay, TG, centre_xy, radius=30.0):
        from scipy.spatial import cKDTree
        kd = cKDTree(centre_xy)
        keys = []
        for ob in lay["objects"]:
            d, _ = kd.query([ob["x"], ob["y"]])
            if d - SM.reach(ob) > radius:
                continue
            X = SM.world(ob, zmax_rel=3.0)
            if len(X):
                keys.append(np.unique(_key(np.floor(X / VOX).astype(np.int64))))
        self.lm_keys = {}
        for q in lay["lang_v1"]["landmarks"]:
            P, _ = PR.world_samples(q)
            k = np.unique(_key(np.floor(P / VOX).astype(np.int64)))
            self.lm_keys[q["id"]] = k
            keys.append(k)
        self.all = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
        self.TG = TG
        self.lms = {q["id"]: q for q in lay["lang_v1"]["landmarks"]}
        self._samp = {}

    def occupied(self, P, excl=None):
        k = _key(np.floor(P / VOX).astype(np.int64))
        j = np.clip(np.searchsorted(self.all, k), 0, len(self.all) - 1)
        occ = self.all[j] == k
        if excl is not None and len(excl):
            j2 = np.clip(np.searchsorted(excl, k), 0, len(excl) - 1)
            occ &= ~(excl[j2] == k)
        return occ

    def cam(self, x, y, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        cx, cy = x + CAM_FWD * c, y + CAM_FWD * s
        z = float(self.TG.height(np.array([x]), np.array([y]))[0]) + Z_TRUNK + CAM_UP
        return np.array([cx, cy, z]), c, s

    def samples(self, lid):
        if lid not in self._samp:
            P, N = PR.world_samples(self.lms[lid])
            self._samp[lid] = (P, N)
        return self._samp[lid]

    def view(self, lid, pose, rng=None):
        """dict(in_frame, vis_frac, area_px, in_view, readable, dist, bbox) of landmark lid from pose (x, y, yaw)"""
        C, c, s = self.cam(*pose)
        P, N = self.samples(lid)
        d = P - C
        front = (N * -d).sum(1) > 0
        xb = c * d[:, 0] + s * d[:, 1]; yb = -s * d[:, 0] + c * d[:, 1]; zb = d[:, 2]
        u = W / 2 - FX * yb / np.maximum(xb, 1e-6); v = H / 2 - FX * zb / np.maximum(xb, 1e-6)
        inimg = front & (xb > 0.3) & (xb < 30) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        q = self.lms[lid]
        dist = math.hypot(q["x"] - pose[0], q["y"] - pose[1])
        out = dict(dist=round(dist, 2), in_frame=int(inimg.sum()), vis_frac=0.0, area_px=0.0, in_view=False,
                   readable=False, bbox=None)
        if inimg.sum() < 3:
            return out
        idx = np.nonzero(inimg)[0]
        if len(idx) > NPT:
            idx = idx[np.linspace(0, len(idx) - 1, NPT).astype(int)]
        Pt = P[idx]
        L = np.linalg.norm(Pt - C, axis=1)
        n = np.maximum(1, ((L - 0.07) / 0.04).astype(int))
        m = int(n.max())
        tt = (np.arange(m)[None, :] * 0.04) / np.maximum(L[:, None], 1e-6)          # fraction along each ray
        valid = np.arange(m)[None, :] < n[:, None]
        R = C[None, None, :] + tt[..., None] * (Pt - C)[:, None, :]
        Rf = R[valid]
        blk = self.occupied(Rf, self.lm_keys[lid])
        gz = self.TG.height(Rf[:, 0], Rf[:, 1])
        blk |= Rf[:, 2] < gz
        B = np.zeros(valid.shape, bool); B[valid] = blk
        vis = ~B.any(1)
        from scipy.spatial import ConvexHull
        uv = np.stack([u[inimg], v[inimg]], 1)
        try:
            area = float(ConvexHull(uv).volume)
        except Exception:
            area = 0.0
        vf = float(vis.mean())
        out.update(vis_frac=round(vf, 3), area_px=round(vf * area, 1), n_vis=int(vis.sum()),
                   bbox=[round(float(uv[:, 0].min()), 1), round(float(uv[:, 1].min()), 1), round(float(uv[:, 0].max()), 1),
                         round(float(uv[:, 1].max()), 1)])
        out["in_view"] = bool(out["area_px"] >= IN_VIEW_PX and vis.sum() >= 5)
        out["readable"] = bool(out["area_px"] >= READ_PX)
        return out

    def scene_view(self, pose):
        """views of every landmark from pose; adds the salience rank (by area_px, 1 = most salient, in-view only)"""
        V = {lid: self.view(lid, pose) for lid in self.lms}
        order = sorted([k for k in V if V[k]["in_view"]], key=lambda k: -V[k]["area_px"])
        for r, k in enumerate(order):
            V[k]["rank"] = r + 1
        return V
