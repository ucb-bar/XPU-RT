"""Nameable landmark props of forest_ground_lang_v1 (procedural; no external assets).

Each prop is a list of primitives in its local frame: origin = base point on the ground, +x = the side that faces the
robot's approach (the prop is yawed to face the trail point 6 m before it), z up. Primitive types: box (centre, size),
cyl (centre of the base, radius, height, axis z), cone (base centre, radius, height), sphere (centre, radius), prism
(tent: ridge along x). One table drives (i) the Isaac USD prims (OmniPBR colour materials, PhysX colliders),
(ii) the surface samples with outward normals used by the planner raster, the trunk-box obstacle test, the visibility
check and the maps.

Kinds and dimensions (m):
  flag      grey pole r 0.02 h 1.00; coloured cloth 0.55 x 0.38 (0.02 thick) at 0.60-0.98, beside the pole, facing +x
  signpost  brown post 0.08 x 0.08 x 0.95; coloured board 0.55 x 0.35 (0.04 thick) at 0.55-0.90, facing +x
  cone      coloured traffic cone r 0.17 h 0.55 on a 0.38 x 0.38 x 0.03 plate of the same colour
  crate     coloured painted crate 0.50 x 0.50 x 0.45
  tent      coloured A-frame tent, 1.50 (x, ridge) x 1.30 (y), ridge 1.00 high; triangular door face towards +x
  backpack  coloured pack 0.24 x 0.34 x 0.48 with a lid 0.26 x 0.36 x 0.06 and a darker front pocket
  bench     brown wooden bench: seat 0.40 x 1.30 at 0.45 m, four legs, backrest 0.30 high (no colour attribute)
  cairn     five stacked grey stones (radii 0.24-0.08), about 0.85 m (no colour attribute)
"""
import math
import numpy as np

COLOURS = {"red": (0.70, 0.04, 0.04), "blue": (0.04, 0.16, 0.70), "yellow": (0.90, 0.75, 0.05),
           "white": (0.90, 0.90, 0.88), "orange": (0.95, 0.40, 0.03)}
WOOD = (0.35, 0.22, 0.12)
METAL = (0.55, 0.55, 0.55)
STONE = (0.45, 0.44, 0.42)
COLOUR_KINDS = ("flag", "signpost", "cone", "crate", "tent", "backpack")
UNIQUE_KINDS = ("bench", "cairn")
KINDS = COLOUR_KINDS + UNIQUE_KINDS
NOUN = {"flag": "flag", "signpost": "signpost", "cone": "traffic cone", "crate": "crate", "tent": "tent",
        "backpack": "backpack", "bench": "bench", "cairn": "stone cairn"}
# alternative nouns: train-time synonyms and held-out synonyms (instructions.py)
NOUN_TRAIN_ALT = {"signpost": ["sign"], "cone": ["cone"], "crate": ["box"], "cairn": ["cairn"], "backpack": ["bag"]}
NOUN_HELDOUT = {"flag": ["banner"], "signpost": ["marker post"], "cone": ["pylon"], "crate": ["wooden box"],
                "tent": ["shelter"], "backpack": ["rucksack"], "bench": ["seat"], "cairn": ["pile of stones"]}


def prims(kind, colour=None):
    c = COLOURS.get(colour, (0.5, 0.5, 0.5))
    dark = tuple(0.7 * v for v in c)
    if kind == "flag":
        return [dict(t="cyl", p=(0, 0, 0), r=0.02, h=1.00, rgb=METAL),
                dict(t="box", p=(0, 0.295, 0.79), s=(0.02, 0.55, 0.38), rgb=c)]
    if kind == "signpost":
        return [dict(t="box", p=(0, 0, 0.475), s=(0.08, 0.08, 0.95), rgb=WOOD),
                dict(t="box", p=(0.06, 0, 0.725), s=(0.04, 0.55, 0.35), rgb=c)]
    if kind == "cone":
        return [dict(t="box", p=(0, 0, 0.015), s=(0.38, 0.38, 0.03), rgb=c),
                dict(t="cone", p=(0, 0, 0.03), r=0.17, h=0.55, rgb=c)]
    if kind == "crate":
        return [dict(t="box", p=(0, 0, 0.225), s=(0.50, 0.50, 0.45), rgb=c)]
    if kind == "tent":
        return [dict(t="prism", p=(0, 0, 0), s=(1.50, 1.30, 1.00), rgb=c)]
    if kind == "backpack":
        return [dict(t="box", p=(0, 0, 0.24), s=(0.24, 0.34, 0.48), rgb=c),
                dict(t="box", p=(0, 0, 0.51), s=(0.26, 0.36, 0.06), rgb=c),
                dict(t="box", p=(0.15, 0, 0.17), s=(0.06, 0.24, 0.18), rgb=dark)]
    if kind == "bench":
        out = [dict(t="box", p=(0, 0, 0.45), s=(0.40, 1.30, 0.05), rgb=WOOD),
               dict(t="box", p=(-0.18, 0, 0.75), s=(0.04, 1.30, 0.30), rgb=WOOD)]
        for x in (-0.15, 0.15):
            for y in (-0.55, 0.55):
                out.append(dict(t="box", p=(x, y, 0.2125), s=(0.06, 0.06, 0.425), rgb=WOOD))
        out.append(dict(t="box", p=(-0.18, 0.55, 0.6), s=(0.04, 0.06, 0.3), rgb=WOOD))
        out.append(dict(t="box", p=(-0.18, -0.55, 0.6), s=(0.04, 0.06, 0.3), rgb=WOOD))
        return out
    if kind == "cairn":
        out, z = [], 0.0
        for r in (0.24, 0.19, 0.15, 0.11, 0.08):
            out.append(dict(t="sphere", p=(0.01 * len(out), -0.01 * len(out), z + r * 0.85), r=r, rgb=STONE))
            z += r * 1.6
        return out
    raise KeyError(kind)


def describe(kind, colour):
    return NOUN[kind] if colour is None else f"{colour} {NOUN[kind]}"


# ---------------------------------------------------------------- surface samples (local frame, with normals)
def _box(p, s, h):
    out = []
    for ax in range(3):
        for sg in (-1, 1):
            u, v = [a for a in range(3) if a != ax]
            nu = max(2, int(math.ceil(s[u] / h)) + 1); nv = max(2, int(math.ceil(s[v] / h)) + 1)
            U, Vv = np.meshgrid(np.linspace(-s[u] / 2, s[u] / 2, nu), np.linspace(-s[v] / 2, s[v] / 2, nv))
            P = np.zeros((U.size, 3)); P[:, u] = U.ravel(); P[:, v] = Vv.ravel(); P[:, ax] = sg * s[ax] / 2
            N = np.zeros_like(P); N[:, ax] = sg
            out.append((P + np.array(p), N))
    return out


def _cyl(p, r, hh, h):
    na = max(8, int(2 * math.pi * r / h)); nz = max(2, int(hh / h) + 1)
    A, Z = np.meshgrid(np.linspace(0, 2 * math.pi, na, endpoint=False), np.linspace(0, hh, nz))
    P = np.stack([r * np.cos(A).ravel(), r * np.sin(A).ravel(), Z.ravel()], 1)
    N = np.stack([np.cos(A).ravel(), np.sin(A).ravel(), 0 * A.ravel()], 1)
    return [(P + np.array(p), N)]


def _cone(p, r, hh, h):
    nz = max(2, int(math.hypot(r, hh) / h) + 1)
    out_P, out_N = [], []
    sl = r / math.hypot(r, hh)
    for z in np.linspace(0, hh, nz):
        rr = r * (1 - z / hh)
        na = max(6, int(2 * math.pi * rr / h))
        a = np.linspace(0, 2 * math.pi, na, endpoint=False)
        out_P.append(np.stack([rr * np.cos(a), rr * np.sin(a), np.full_like(a, z)], 1))
        n = np.stack([np.cos(a) * hh, np.sin(a) * hh, np.full_like(a, r)], 1); n /= np.linalg.norm(n, axis=1)[:, None]
        out_N.append(n)
    return [(np.concatenate(out_P) + np.array(p), np.concatenate(out_N))]


def _sphere(p, r, h):
    n = max(20, int(4 * math.pi * r * r / (h * h)))
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = math.pi * (1 + 5 ** 0.5) * i
    N = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    return [(N * r + np.array(p), N)]


def _prism(p, s, h):
    L, Wd, H = s
    out = []
    # two triangular end faces (x = +-L/2)
    for sg in (-1, 1):
        ny = max(2, int(Wd / h) + 1); nz = max(2, int(H / h) + 1)
        Y, Z = np.meshgrid(np.linspace(-Wd / 2, Wd / 2, ny), np.linspace(0, H, nz))
        m = np.abs(Y) <= (Wd / 2) * (1 - Z / H) + 1e-9
        P = np.stack([np.full(m.sum(), sg * L / 2), Y[m], Z[m]], 1)
        N = np.zeros_like(P); N[:, 0] = sg
        out.append((P + np.array(p), N))
    # two roof faces
    sl = math.hypot(Wd / 2, H)
    for sg in (-1, 1):
        nx = max(2, int(L / h) + 1); nu = max(2, int(sl / h) + 1)
        X, U = np.meshgrid(np.linspace(-L / 2, L / 2, nx), np.linspace(0, 1, nu))
        P = np.stack([X.ravel(), sg * (Wd / 2) * (1 - U.ravel()), H * U.ravel()], 1)
        n = np.array([0.0, sg * H, Wd / 2]); n /= np.linalg.norm(n)
        out.append((P + np.array(p), np.tile(n, (len(P), 1))))
    return out


def samples_local(kind, colour=None, h=0.02):
    """(P (n, 3), N (n, 3)) surface samples of the prop in its local frame, spacing ~h."""
    parts = []
    for q in prims(kind, colour):
        t = q["t"]
        if t == "box":
            parts += _box(q["p"], q["s"], h)
        elif t == "cyl":
            parts += _cyl(q["p"], q["r"], q["h"], h)
        elif t == "cone":
            parts += _cone(q["p"], q["r"], q["h"], h)
        elif t == "sphere":
            parts += _sphere(q["p"], q["r"], h)
        elif t == "prism":
            parts += _prism(q["p"], q["s"], h)
    P = np.concatenate([a for a, _ in parts]); N = np.concatenate([b for _, b in parts])
    return P, N


_LOC = {}


def footprint_r(kind):
    if kind not in _LOC:
        P, _ = samples_local(kind, None)
        _LOC[kind] = float(np.hypot(P[:, 0], P[:, 1]).max())
    return _LOC[kind]


def height(kind):
    P, _ = samples_local(kind, None)
    return float(P[:, 2].max())


def world_samples(lm, h=0.02):
    """world samples (P, N) of a placed landmark dict (x, y, z, yaw, kind, colour)."""
    P, N = samples_local(lm["kind"], lm.get("colour"), h)
    c, s = math.cos(lm["yaw"]), math.sin(lm["yaw"])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return P @ R.T + np.array([lm["x"], lm["y"], lm["z"]]), N @ R.T


# ---------------------------------------------------------------- Isaac / USD
def build_usd(stage, root, lm, collide=True, mat_cache=None):
    """Define the landmark's prims under `root` (Xform at its pose). OmniPBR colour materials (the scene's own material
    type, fpr.usd_build.omnipbr); PhysX static colliders on every primitive if `collide` (tent: convex hull)."""
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, Vt
    from fpr.usd_build import omnipbr
    mat_cache = {} if mat_cache is None else mat_cache
    xf = UsdGeom.Xform.Define(stage, root)
    if xf.GetOrderedXformOps():         # already composed into this env (Isaac Lab clones envs from env_0)
        return xf
    xf.AddTranslateOp().Set(Gf.Vec3d(lm["x"], lm["y"], lm["z"]))
    xf.AddRotateZOp().Set(math.degrees(lm["yaw"]))
    for k, q in enumerate(prims(lm["kind"], lm.get("colour"))):
        path = f"{root}/p{k}"
        t = q["t"]
        if t == "box":
            g = UsdGeom.Cube.Define(stage, path); g.CreateSizeAttr(1.0)
            x = UsdGeom.Xformable(g); x.AddTranslateOp().Set(Gf.Vec3d(*q["p"])); x.AddScaleOp().Set(Gf.Vec3f(*q["s"]))
        elif t == "cyl":
            g = UsdGeom.Cylinder.Define(stage, path); g.CreateRadiusAttr(q["r"]); g.CreateHeightAttr(q["h"]); g.CreateAxisAttr("Z")
            UsdGeom.Xformable(g).AddTranslateOp().Set(Gf.Vec3d(q["p"][0], q["p"][1], q["p"][2] + q["h"] / 2))
        elif t == "cone":
            g = UsdGeom.Cone.Define(stage, path); g.CreateRadiusAttr(q["r"]); g.CreateHeightAttr(q["h"]); g.CreateAxisAttr("Z")
            UsdGeom.Xformable(g).AddTranslateOp().Set(Gf.Vec3d(q["p"][0], q["p"][1], q["p"][2] + q["h"] / 2))
        elif t == "sphere":
            g = UsdGeom.Sphere.Define(stage, path); g.CreateRadiusAttr(q["r"])
            UsdGeom.Xformable(g).AddTranslateOp().Set(Gf.Vec3d(*q["p"]))
        elif t == "prism":
            L, Wd, H = q["s"]
            pts = [(-L / 2, -Wd / 2, 0), (-L / 2, Wd / 2, 0), (-L / 2, 0, H), (L / 2, -Wd / 2, 0), (L / 2, Wd / 2, 0), (L / 2, 0, H)]
            faces = [(0, 2, 1), (3, 4, 5), (0, 3, 5), (0, 5, 2), (1, 2, 5), (1, 5, 4), (0, 1, 4), (0, 4, 3)]
            g = UsdGeom.Mesh.Define(stage, path)
            g.CreatePointsAttr([Gf.Vec3f(*v) for v in pts]); g.CreateFaceVertexCountsAttr([3] * len(faces))
            g.CreateFaceVertexIndicesAttr([i for f in faces for i in f]); g.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            g.CreateDoubleSidedAttr(True)
        key = tuple(round(v, 3) for v in q["rgb"])
        if key not in mat_cache:
            mat_cache[key] = omnipbr(stage, f"/World/LandmarkLooks/m{len(mat_cache)}", color=key, rough_const=0.65)
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat_cache[key])
        if collide:
            UsdPhysics.CollisionAPI.Apply(g.GetPrim())
            if t == "prism":
                UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr("convexHull")
    return xf
