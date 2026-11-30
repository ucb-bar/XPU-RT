"""Geometric fallback for the ground-truth semantic image: pixels the renderer leaves UNLABELLED (geometry inside nested
instancers / point instancers of the vegetation assets, whose semantics are not inherited from the object prim) are
classified from the scene's rendered-surface samples (forest_ground fg2.samples, the same samples behind the colliders
and the obstacle outcome).

Per trail a 0.10 m voxel set of every placed object's samples is built (class rigid = 2 / soft = 1, rigid wins), cached
in $VIP_VOX_CACHE. A pixel is back-projected with the GT z-depth and the camera pose; its class is the highest class in the
3 x 3 x 3 voxel neighbourhood (rigid -> vegetation, soft -> terrain); no voxel -> terrain if within 0.15 m of the terrain
height, else vegetation (the remaining unlabelled geometry is canopy foliage of point-instanced leaves, which the sample
extraction does not cover: 9-40 m away on bring-up frames; every non-object surface of the scene is labelled);
depth > 80 m or non-finite -> sky.
"""
import math, os
import numpy as np

RES = 0.10
CACHE = os.environ.get("VIP_VOX_CACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "vox_cache"))


class Vox:
    def __init__(self, lay, tag=None):
        from fg2.classes import obj_class
        from fg2 import samples as SM
        lo = np.array(lay["bounds"][0], np.float64) - 5.0
        self.lo = np.array([lo[0], lo[1], -50.0])
        self.n = np.array([4096, 4096, 2048], np.int64)
        f = os.path.join(CACHE, f"vox_{tag}.npz") if tag else None
        if f and os.path.exists(f):
            d = np.load(f); self.keys, self.cls = d["keys"], d["cls"]
            return
        K, C = [], []
        for ob in lay["objects"]:
            P = SM.world(ob)
            if not len(P):
                continue
            k = np.unique(self._key(P))
            K.append(k); C.append(np.full(len(k), 2 if obj_class(ob["kind"], ob["id"], ob["scale"]) == "rigid" else 1, np.uint8))
        K = np.concatenate(K); C = np.concatenate(C)
        o = np.lexsort((-C.astype(np.int64), K))          # per key, rigid first
        K, C = K[o], C[o]
        first = np.r_[True, K[1:] != K[:-1]]
        self.keys, self.cls = K[first], C[first]
        if f:
            os.makedirs(CACHE, exist_ok=True)
            np.savez_compressed(f, keys=self.keys, cls=self.cls)

    def dense(self):
        """dense uint8 grid over the keys' bounding box, dilated by one voxel (3x3x3 max) for O(1) lookups."""
        from scipy.ndimage import grey_dilation
        i = np.stack([self.keys // (self.n[1] * self.n[2]), (self.keys // self.n[2]) % self.n[1], self.keys % self.n[2]], 1)
        self.g0 = i.min(0) - 1; shp = i.max(0) - self.g0 + 2
        G = np.zeros(shp, np.uint8); j = i - self.g0
        G[j[:, 0], j[:, 1], j[:, 2]] = self.cls
        self.G = grey_dilation(G, size=(3, 3, 3))
        return self

    def _idx(self, P):
        return np.floor((P - self.lo) / RES).astype(np.int64)

    def _key(self, P):
        i = self._idx(P)
        i = np.clip(i, 0, self.n - 1)
        return (i[:, 0] * self.n[1] + i[:, 1]) * self.n[2] + i[:, 2]

    def lookup(self, P):
        """(m, 3) env-local points -> class 0 none / 1 soft / 2 rigid (max over the 3x3x3 neighbourhood)."""
        i0 = self._idx(P)
        if getattr(self, "G", None) is not None:
            j = i0 - self.g0
            ok = np.all((j >= 0) & (j < np.array(self.G.shape)), 1)
            out = np.zeros(len(P), np.uint8)
            out[ok] = self.G[j[ok, 0], j[ok, 1], j[ok, 2]]
            return out
        out = np.zeros(len(P), np.uint8)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    i = np.clip(i0 + np.array([dx, dy, dz]), 0, self.n - 1)
                    k = (i[:, 0] * self.n[1] + i[:, 1]) * self.n[2] + i[:, 2]
                    j = np.searchsorted(self.keys, k)
                    j = np.clip(j, 0, len(self.keys) - 1)
                    hit = self.keys[j] == k
                    out = np.maximum(out, np.where(hit, self.cls[j], 0))
        return out


def fill(cidx, depth, K, cam_pos, cam_q, vox, ground_z, static_id, cid):
    """Replace static (unlabelled) pixels of one class image in place. depth (H, W) z-depth, K 3x3, cam_pos (3,) env-local,
    cam_q (w, x, y, z) of the camera's world-convention frame (x fwd, y left, z up). Returns the number of pixels filled."""
    m = cidx == static_id
    if not m.any():
        return 0
    v, u = np.nonzero(m)
    d = depth[v, u].astype(np.float64)
    sky = ~np.isfinite(d) | (d > 80.0)
    out = np.full(len(d), static_id, np.uint8)
    out[sky] = cid["sky"]
    g = ~sky
    if g.any():
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        pc = np.stack([d[g], -(u[g] - cx) / fx * d[g], -(v[g] - cy) / fy * d[g]], 1)
        w, x, y, z = cam_q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        P = pc @ R.T + np.asarray(cam_pos, np.float64)
        c = vox.lookup(P)
        r = np.full(len(P), static_id, np.uint8)
        r[c == 2] = cid["vegetation"]; r[c == 1] = cid["terrain"]
        none = c == 0
        if none.any():
            gz = np.asarray(ground_z(P[none, 0], P[none, 1]))
            low = (P[none, 2] - gz) < 0.15
            r[np.where(none)[0][low]] = cid["terrain"]; r[np.where(none)[0][~low]] = cid["vegetation"]
        out[g] = r
    cidx[v, u] = out
    return int(m.sum())
