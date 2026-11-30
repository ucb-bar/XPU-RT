"""PhysX collider geometry of forest_ground_v2 rigid objects (built offline, numpy only; loaded by the Isaac harness).

Per rigid object (classes.py) whose rendered samples reach within COLL_CORRIDOR (6 m) of the main-trail centreline:
the rendered, alpha-masked surface samples (samples.py, C167 model) below COLL_ZTOP (0.8 m) above the local terrain
are voxelised on a world-aligned COLL_VOX (3 cm) grid; the collider is the closed shell of exposed voxel faces
(two triangles per face), env-local coordinates. Every sample lies inside the shell by construction; the shell
over-covers by at most one voxel diagonal (reported as vertex-to-nearest-sample distances).

build(lay) -> dict(verts (V, 3) float32, faces (F, 3) int32, obj_v0/obj_f0 offsets per object, obj_i (layout object
index), obj_kind, obj_id, fit stats). Cached as cache/colliders_v2/<split>_<seed>.npz.
"""
import hashlib, json, os
import numpy as np
from scipy.spatial import cKDTree

from .common import CACHE, COLL_CORRIDOR, COLL_VOX, COLL_ZTOP, fpr_path
from . import classes as CL
from . import samples as SM
from .layout_v2 import Centre, split_of, trail_grid

DIRS = [((1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
        ((-1, 0, 0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
        ((0, 1, 0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
        ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
        ((0, 0, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
        ((0, 0, -1), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)))]
OFF = 1 << 20
VOX_FOLIAGE = 0.05                 # m: trees, shrubs, saplings (foliage); solid kinds use COLL_VOX
VOX_OF = {'tree': VOX_FOLIAGE, 'shrub': VOX_FOLIAGE}


def _key(I):
    return ((I[:, 0] + OFF) << 42) | ((I[:, 1] + OFF) << 21) | (I[:, 2] + OFF)


def shell(X, vox=COLL_VOX, close=1):
    """closed surface of the voxels occupied by points X (world-aligned grid of pitch vox), after a binary closing of
    `close` voxels and filling enclosed cavities; exposed faces merged into strips along one in-plane axis.
    -> (verts float64, faces int32). Every point of X lies inside the surface."""
    from scipy import ndimage
    I = np.floor(X / vox).astype(np.int64)
    lo = I.min(0) - (close + 1); hi = I.max(0) + (close + 1)
    G = np.zeros(tuple(hi - lo + 1), bool)
    J = I - lo
    G[J[:, 0], J[:, 1], J[:, 2]] = True
    if close > 0:
        st = ndimage.generate_binary_structure(3, 1)
        G = ndimage.binary_closing(G, structure=st, iterations=close) | G
    G = ndimage.binary_fill_holes(G)
    quads = []
    for ax in range(3):
        for sgn in (1, -1):
            nb = np.zeros_like(G)
            if sgn > 0:
                sl = [slice(None)] * 3; sl[ax] = slice(0, -1); sl2 = [slice(None)] * 3; sl2[ax] = slice(1, None)
                nb[tuple(sl)] = G[tuple(sl2)]
            else:
                sl = [slice(None)] * 3; sl[ax] = slice(1, None); sl2 = [slice(None)] * 3; sl2[ax] = slice(0, -1)
                nb[tuple(sl)] = G[tuple(sl2)]
            F = G & ~nb                                     # exposed faces, (i, j, k) of the voxel
            ua = (ax + 1) % 3; va = (ax + 2) % 3            # in-plane axes; merge runs along ua
            Fm = np.moveaxis(F, (ax, va, ua), (0, 1, 2))     # (plane, v, u)
            pad = np.zeros(Fm.shape[:2] + (1,), bool)
            D = np.diff(np.concatenate([pad, Fm, pad], 2).astype(np.int8), axis=2)
            st_ = np.argwhere(D == 1); en_ = np.argwhere(D == -1)   # same order: run starts / ends (exclusive)
            if not len(st_):
                continue
            w = 1 if sgn > 0 else 0
            plane = st_[:, 0] + w; v0 = st_[:, 1]; u0 = st_[:, 2]; u1 = en_[:, 2]
            C = np.zeros((len(st_), 4, 3), np.int64)
            corners = [(u0, v0), (u1, v0), (u1, v0 + 1), (u0, v0 + 1)]
            for c, (uu, vv) in enumerate(corners):
                C[:, c, ax] = plane; C[:, c, ua] = uu; C[:, c, va] = vv
            if sgn < 0:
                C = C[:, ::-1]
            quads.append(C)
    Q = np.concatenate(quads) + lo
    Cv, inv = np.unique(Q.reshape(-1, 3), axis=0, return_inverse=True)
    inv = inv.reshape(-1, 4)
    Fc = np.concatenate([inv[:, [0, 1, 2]], inv[:, [0, 2, 3]]]).astype(np.int32)
    return Cv.astype(np.float64) * vox, Fc


def surface_fit(P, F, X, rng, n=4000):
    """over-coverage of the collider: distance from area-weighted random points on its triangles to the nearest
    rendered sample -> (p50, p95, max, n samples). Under-coverage is zero by construction."""
    T = P[F]
    a = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    k = rng.choice(len(T), size=n, p=a / a.sum())
    r1 = np.sqrt(rng.random(n)); r2 = rng.random(n)
    Y = (1 - r1)[:, None] * T[k, 0] + (r1 * (1 - r2))[:, None] * T[k, 1] + (r1 * r2)[:, None] * T[k, 2]
    d, _ = cKDTree(X).query(Y)
    return float(np.median(d)), float(np.percentile(d, 95)), float(d.max()), len(X)


def build(lay, use_cache=True):
    split, seed = lay["split"], lay["seed"]
    d = os.path.join(CACHE, "colliders_v2"); os.makedirs(d, exist_ok=True)
    f = os.path.join(d, f"{split}_{seed}.npz")
    if use_cache and os.path.exists(f):
        z = np.load(f, allow_pickle=False)
        return {k: z[k] for k in z.files}
    fpr_path()
    from fpr.layout import LayoutGeom
    TG = trail_grid(lay)
    geom, C = TG, TG.C
    V, Fc, v0, f0, oi, ok_, oid, fit = [], [], [0], [0], [], [], [], []
    nv = 0
    rng = np.random.default_rng([int(seed), 5])
    for i, ob in enumerate(lay["objects"]):
        if CL.obj_class(ob["kind"], ob["id"], ob["scale"]) != "rigid":
            continue
        d0, _ = C.dist(np.array([[ob["x"], ob["y"]]]))
        if d0[0] - SM.reach(ob) > COLL_CORRIDOR:
            continue
        X = SM.world_band(ob, geom, -10.0, COLL_ZTOP)
        if not len(X):
            continue
        dd = TG.cdist(X[:, 0], X[:, 1])
        if dd.min() > COLL_CORRIDOR:
            continue
        P, F = shell(X, vox=VOX_OF.get(ob['kind'], COLL_VOX) if not ob['id'].startswith(CL.SAPLINGS) else VOX_FOLIAGE)
        fit.append(surface_fit(P, F, X, rng))
        V.append(P.astype(np.float32)); Fc.append(F + 0)      # per-object local face indices
        nv += len(P)
        v0.append(v0[-1] + len(P)); f0.append(f0[-1] + len(F))
        oi.append(i); ok_.append(ob["kind"]); oid.append(ob["id"])
    out = dict(verts=np.concatenate(V) if V else np.zeros((0, 3), np.float32),
               faces=np.concatenate(Fc) if Fc else np.zeros((0, 3), np.int32),
               obj_v0=np.array(v0, np.int64), obj_f0=np.array(f0, np.int64), obj_i=np.array(oi, np.int32),
               obj_kind=np.array(ok_), obj_id=np.array(oid), fit=np.array(fit, np.float64).reshape(-1, 4),
               vox=np.float64(COLL_VOX), ztop=np.float64(COLL_ZTOP), corridor=np.float64(COLL_CORRIDOR))
    np.savez_compressed(f, **out)
    return out


def md5_file(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


if __name__ == "__main__":
    import sys, time
    from .layout_v2 import make_layout_v2
    for a in sys.argv[1:]:
        sd = int(a); t = time.time()
        L = make_layout_v2(sd)
        B = build(L, use_cache=False)
        kinds = {}
        for k, (a0, a1) in zip(B["obj_kind"], zip(B["obj_f0"][:-1], B["obj_f0"][1:])):
            kinds.setdefault(str(k), [0, 0]); kinds[str(k)][0] += 1; kinds[str(k)][1] += int(a1 - a0)
        fit = B["fit"]
        print(sd, f"{time.time() - t:.0f}s objs {len(B['obj_i'])} tris {len(B['faces'])} verts {len(B['verts'])} by kind {kinds} "
              f"fit p95 med {np.median(fit[:, 1]):.3f} max {fit[:, 2].max():.3f}", flush=True)
