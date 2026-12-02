"""forest_ground_lang_v1 layouts: forked trail (base_layout), nameable landmarks, corridors cleared for a ground robot.

make_scene(seed, split) -> layout dict (JSON-cached in cache/lang_v1/scenes/<split>_<seed>.json) = the fpr layout of
base_layout (fork on every trail) with:
  lay["lang_v1"] = dict(landmarks=[...], approaches={id: [[x, y], ...]}, fork=dict(s_j, side, ...), moves, removed, ...)
Steps (all deterministic in the seed; rng = default_rng([seed, 0x1A46])):
  1. Landmark slots (PREDECLARE section 2): two fork markers (one per branch, outer side, 4.0-6.0 m past the
     junction, where both are inside the camera's field of view on the approach; if 60 draws fail, 60 more at
     3-8 m), side landmarks along the main trail before the junction, one side landmark per branch 9-13 m past
     the junction, and off-trail goals in the forest beside the trail. Rejection rules: footprint >= 0.65 m from the
     main / spur centrelines; centre distance between two landmarks >= r1 + r2 + 3 m; no rendered sample of a tree, log or rock / stump
     reaching > 0.5 m (0-1.5 m height) within r + 0.3 m; terrain range over the footprint <= 0.25 m; off-trail goals >= r + 1.5 m from
     the other branch.
  2. Attributes: (kind, colour) unique per scene (props.py); groups and draws in _attributes().
  3. Approach curves: per non-marker landmark, a quadratic Bezier from the centreline 3 m before its abeam point,
     through the centreline 1 m before it, to its stop point A (0.6 m from its footprint circle, towards the trail).
  4. Objects overlapping a landmark (any class: samples within r + 0.15 m below the prop height + 0.3 m, or the base
     within r + 0.3 m for objects without samples) are removed.
  4b. Sight clearing: soft vegetation with rendered samples at 0.20-1.60 m above its base inside a landmark's sight
     region (convex hull of its footprint and its approach centreline from 12 m before to 1 m past it) is removed.
  5. Corridor clearance (v2 rule C extended): rigid rendered surface at 0.10-0.50 m >= 0.40 m from the union of
     main centreline (+8 m past its end), spur centreline (+3 m) and approach curves; tall soft vegetation (soft
     samples at 0.25-0.50 m, the camera's height band) >= 0.20 m from the same union. Offenders move outward in
     0.05 m steps (<= 3 m) else are removed (v2 algorithm, union centreline). Step 4 is re-applied after the moves.
"""
import copy, hashlib, json, math, os
import numpy as np
from scipy.spatial import cKDTree

from . import CACHE, VERSION
from .base_layout import make_layout, LayoutGeom, load_catalog, SRC_MD5 as BASE_SRC_MD5, PATCHED_MD5
from . import props as PR
import fg2.layout_v2 as L2
from fg2 import classes as CL, samples as SM
from fg2.common import BAND, D_CLEAR, END_EXT, MOVE_MAX, MOVE_STEP

SCN_DIR = os.path.join(CACHE, "scenes")
SOFT_BAND = (0.25, 0.50)
D_SOFT = 0.20
SPUR_EXT = 3.0
LM_CLEAR = 0.65            # landmark footprint distance from the main / spur centrelines
LM_SEP = 3.0
STOP_GAP = 0.6             # stop point A: this far from the landmark's footprint circle
SIGHT_BACK = 12.0          # m of approach centreline in a landmark's sight region
split_of = L2.split_of


def dense(xy, step=0.05):
    xy = np.asarray(xy, np.float64)
    d = np.hypot(*(xy[1:] - xy[:-1]).T)
    s = np.concatenate([[0], np.cumsum(d)])
    ss = np.arange(0, s[-1] + 1e-9, step)
    return np.stack([np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])], 1)


def extend(xy, ext, step=0.05):
    xy = np.asarray(xy, np.float64)
    t = xy[-1] - xy[-5]; t /= np.linalg.norm(t)
    e = np.arange(step, ext + 1e-9, step)
    return np.concatenate([xy, xy[-1] + e[:, None] * t[None]])


class UCentre:
    """union of centrelines (dense points) with the fg2 Centre interface (xy, kd, dist)"""

    def __init__(self, polys, step=0.02):
        self.xy = np.concatenate([dense(p, step) for p in polys])
        self.kd = cKDTree(self.xy)

    def dist(self, P):
        return self.kd.query(np.asarray(P)[:, :2])


class _Tr:
    def __init__(self, xy):
        self.xy = xy


class UGeom:
    """LayoutGeom stand-in for fg2's TrailGrid / raster: real terrain height, `tr.xy` = union points (bbox, mask)"""

    def __init__(self, geom, xy):
        self.g = geom
        self.tr = _Tr(xy)
        self.height = geom.height


def union_grid(lay):
    """install the union-centreline TrailGrid for this layout in fg2.layout_v2's cache (raster_v2, outcome.TrunkTest,
    colliders.build then use it: corridor masks and object selection around main + spur + approaches)."""
    geom = LayoutGeom(lay)
    polys = corridor_polys(lay)
    C = UCentre(polys)
    U = UGeom(geom, np.concatenate([dense(p, 0.25) for p in polys]))
    TG = L2.TrailGrid(U, C)
    L2._TG.clear()
    L2._TG[(lay["split"], lay["seed"])] = TG
    return TG


def corridor_polys(lay):
    t, sp = lay["trail"], lay["spur"]
    main = extend(np.stack([t["x"], t["y"]], 1), END_EXT)
    spur = extend(np.stack([sp["x"], sp["y"]], 1), SPUR_EXT)
    out = [main, spur]
    if "lang_v1" in lay:
        out += [np.asarray(a) for a in lay["lang_v1"]["approaches"].values()]
    return out


# ---------------------------------------------------------------- polylines
class Poly:
    def __init__(self, xy):
        xy = np.asarray(xy, np.float64)
        d = np.hypot(*(xy[1:] - xy[:-1]).T)
        k = np.concatenate([[True], d > 1e-9])
        self.xy = xy[k]
        self.s = np.concatenate([[0], np.cumsum(np.hypot(*(self.xy[1:] - self.xy[:-1]).T))])
        self.L = float(self.s[-1])

    def at(self, s):
        s = float(np.clip(s, 0, self.L))
        x = np.interp(s, self.s, self.xy[:, 0]); y = np.interp(s, self.s, self.xy[:, 1])
        j = int(np.clip(np.searchsorted(self.s, s) - 1, 0, len(self.s) - 2))
        t = self.xy[j + 1] - self.xy[j]; t = t / (np.linalg.norm(t) + 1e-12)
        return np.array([x, y]), t, np.array([-t[1], t[0]])

    def nearest(self, p):
        d = np.hypot(*(self.xy - np.asarray(p)[None]).T)
        j = int(d.argmin())
        return float(self.s[j]), float(d[j])


def bezier(P0, P1, P2, step=0.1):
    L = np.linalg.norm(P1 - P0) + np.linalg.norm(P2 - P1)
    u = np.linspace(0, 1, max(3, int(L / step) + 1))[:, None]
    return (1 - u) ** 2 * P0 + 2 * (1 - u) * u * P1 + u ** 2 * P2


# ---------------------------------------------------------------- attributes
def _attributes(rng, roles):
    """roles: list of 'fork_main', 'fork_spur', 'side', 'goal'. Returns [(kind, colour or None)] unique per scene.
    fork pair: p 0.6 the same kind (flag or signpost) in two colours, else flag and signpost in one colour.
    side group (side + branch-side slots): two kinds from {flag, signpost, cone, crate}, alternating in random order,
    plus one cairn with p 0.4; goal group: two kinds from {tent, backpack, crate, cone} plus one bench with p 0.4.
    Colours: uniform among those not yet used for that kind."""
    cols = list(PR.COLOURS)
    used = set()
    out = [None] * len(roles)

    def colour_for(kind, avoid=()):
        c = [x for x in cols if (kind, x) not in used and x not in avoid]
        return str(rng.choice(c)) if c else None

    fi = [i for i, r in enumerate(roles) if r.startswith("fork")]
    if len(fi) == 2:
        if rng.random() < 0.6:
            k = str(rng.choice(["flag", "signpost"]))
            c1 = colour_for(k); used.add((k, c1)); c2 = colour_for(k); used.add((k, c2))
            out[fi[0]], out[fi[1]] = (k, c1), (k, c2)
        else:
            c = str(rng.choice(cols)); ks = ["flag", "signpost"]; rng.shuffle(ks)
            out[fi[0]], out[fi[1]] = (ks[0], c), (ks[1], c); used.update({(ks[0], c), (ks[1], c)})
    for grp, pool, uniq in (("side", ["flag", "signpost", "cone", "crate"], "cairn"),
                            ("goal", ["tent", "backpack", "crate", "cone"], "bench")):
        idx = [i for i, r in enumerate(roles) if r == grp]
        if not idx:
            continue
        if grp == "goal":       # goal kinds differ from the side group's kinds (colours suffice for both)
            sk = {o[0] for o, r in zip(out, roles) if o is not None and r == "side"}
            pool = [p for p in pool if p not in sk] if len([p for p in pool if p not in sk]) >= 2 else pool
        ks = list(rng.choice(pool, 2, replace=False))
        seq = [ks[j % 2] for j in range(len(idx))]
        if len(idx) >= 3 and rng.random() < 0.4:
            seq[int(rng.integers(len(idx)))] = uniq
        order = rng.permutation(len(idx))
        for j, i in enumerate(idx):
            k = str(seq[order[j]])
            if k in PR.UNIQUE_KINDS:
                out[i] = (k, None)
            else:
                c = colour_for(k)
                if c is None:          # colours of this kind exhausted: the first kind of the pool with a free colour
                    k = next(p for p in pool + list(PR.COLOUR_KINDS) if colour_for(p) is not None); c = colour_for(k)
                used.add((k, c)); out[i] = (k, c)
    return out


# ---------------------------------------------------------------- landmark placement
def _rigid_kd(lay, geom):
    pts = []
    for ob in lay["objects"]:
        # blockers: trees, logs and rocks / stumps reaching > 0.5 m; smaller rigid objects (shrubs, saplings, roots,
        # small rocks) overlapping a landmark are removed by _overlap_remove instead
        if not (ob["kind"] in ("tree", "log") or (ob["kind"] in ("rock", "stump") and SM.reach(ob) > 0.5)):
            continue
        X = SM.world(ob, zmax_rel=1.5)
        if len(X):
            k = np.unique(np.floor(X[:, :2] / 0.05).astype(np.int64), axis=0)
            pts.append((k + 0.5) * 0.05)
    return cKDTree(np.concatenate(pts)) if pts else None


def place_landmarks(lay, geom, rng):
    t, sp = lay["trail"], lay["spur"]
    main = Poly(np.stack([t["x"], t["y"]], 1)); spur = Poly(np.stack([sp["x"], sp["y"]], 1))
    wm = lambda s: float(np.interp(s, t["s"], t["w"]))
    ws = lambda s: float(np.interp(s, sp["s"], sp["w"]))
    s_j = float(lay["params"]["fork_s"]); fside = int(lay["params"]["fork_side"])
    rkd = _rigid_kd(lay, geom)
    mkd = cKDTree(dense(main.xy, 0.05)); skd = cKDTree(dense(spur.xy, 0.05))
    placed = []
    roles = []
    slots = []           # (role, branch, s_range, side or None, lateral fn)
    slots.append(("fork_main", "main", (s_j + 4.0, s_j + 6.0), -fside, "side"))
    slots.append(("fork_spur", "spur", (4.0, 6.0), fside, "side"))
    n_side = int(min(5, max(2, (s_j - 9.0) // 5.0 + 1)))
    edges = np.linspace(5.0, s_j - 4.0, n_side + 1)
    for k in range(n_side):
        slots.append(("side", "main", (edges[k], edges[k + 1]), None, "side"))
    slots.append(("side", "main", (s_j + 9.0, min(s_j + 13.0, main.L - 4.0)), None, "side"))
    slots.append(("side", "spur", (9.0, 13.0), None, "side"))
    n_goal = 4 if main.L > 60 else 3
    for k in range(n_goal):
        slots.append(("goal", None, None, None, "goal"))
    attrs = _attributes(rng, [s[0] for s in slots])
    rejected = 0
    for (role, br, srange, side, lat_kind), (kind, colour) in zip(slots, attrs):
        r = PR.footprint_r(kind)
        ok = False
        for _try in range(120 if role.startswith("fork") else 60):
            if _try == 60:          # fork markers are mandatory: second round over 3-8 m past the junction
                srange = (s_j + 3.0, s_j + 8.0) if role == "fork_main" else (3.0, 8.0)
            b = br or ("main" if rng.random() < 0.7 else "spur")
            P = main if b == "main" else spur
            if srange is None:
                lo, hi = (6.0, P.L - 6.0) if b == "main" else (6.0, P.L - 3.0)
                s = float(rng.uniform(lo, hi))
            else:
                if srange[1] - srange[0] < 0.5:
                    break
                s = float(rng.uniform(*srange))
            sd = side if side is not None else (1 if rng.random() < 0.5 else -1)
            w = wm(s) if b == "main" else ws(s)
            if lat_kind == "side":
                lat = w / 2 + r + float(rng.uniform(0.25, 0.6))
                lat = max(lat, LM_CLEAR + r)
            else:
                lat = w / 2 + r + float(rng.uniform(1.6, 2.6))
            c, tt, nn = P.at(s)
            xy = c + sd * lat * nn
            # rules
            dm = mkd.query(xy)[0]; ds = skd.query(xy)[0]
            if min(dm, ds) < r + LM_CLEAR:
                continue
            if lat_kind == "goal" and (ds if b == "main" else dm) < r + 1.5 and not (b == "main" and s < s_j - 6):
                continue
            if any(math.hypot(xy[0] - q["x"], xy[1] - q["y"]) < r + q["r"] + LM_SEP for q in placed):
                continue
            if rkd is not None and rkd.query(xy)[0] < r + 0.3:
                continue
            g = np.linspace(-r, r, 5)
            GX, GY = np.meshgrid(xy[0] + g, xy[1] + g)
            H = geom.height(GX.ravel(), GY.ravel())
            if H.max() - H.min() > 0.25:
                continue
            # face the trail point 6 m before the abeam point (the robot's approach)
            cb, _, _ = P.at(s - 6.0) if (b == "main" or s >= 6.0) else main.at(s_j - (6.0 - s))
            yaw = math.atan2(cb[1] - xy[1], cb[0] - xy[0])
            ok = True
            break
        if not ok:
            rejected += 1
            continue
        lm = dict(id=f"L{len(placed)}", role=role, branch=b, s=round(s, 3), side=sd, lat=round(lat, 3), kind=kind,
                  colour=colour, desc=PR.describe(kind, colour), r=round(r, 3), height=round(PR.height(kind), 3),
                  x=round(float(xy[0]), 3), y=round(float(xy[1]), 3), z=round(float(H.min()) - 0.02, 3),
                  yaw=round(yaw, 4))
        # stop point and approach curve (fork markers: none)
        u = xy - c; u = u / np.linalg.norm(u)
        A = c + max(0.0, lat - r - STOP_GAP) * u
        lm["stop"] = [round(float(A[0]), 3), round(float(A[1]), 3)]
        lm["abeam"] = [round(float(c[0]), 3), round(float(c[1]), 3)]
        placed.append(lm)
    return placed, rejected, main, spur, s_j, fside


def approach_curve(lm, main, spur, s_j):
    """quadratic Bezier from the route centreline 3 m before the abeam point, through the centreline 1 m before it,
    to the stop point. On the spur, arcs before the junction continue on the main trail."""
    def route_pt(s):
        if lm["branch"] == "main":
            return main.at(s)[0]
        return spur.at(s)[0] if s >= 0 else main.at(s_j + s)[0]
    s = lm["s"]
    P0, P1, P2 = route_pt(s - 3.0), route_pt(s - 1.0), np.array(lm["stop"])
    return bezier(P0, P1, P2)


# ---------------------------------------------------------------- object edits
def _overlap_remove(lay, lms):
    keep, gone = [], []
    for i, ob in enumerate(lay["objects"]):
        hit = None
        for q in lms:
            dc = math.hypot(ob["x"] - q["x"], ob["y"] - q["y"])
            rr = SM.reach(ob)
            if dc - rr > q["r"] + 0.3:
                continue
            X = SM.world(ob, zmax_rel=q["height"] + 0.3)
            if len(X):
                if (np.hypot(X[:, 0] - q["x"], X[:, 1] - q["y"]) < q["r"] + 0.15).any():
                    hit = q["id"]; break
            elif dc < q["r"] + 0.3:
                hit = q["id"]; break
        if hit is None:
            keep.append(i)
        else:
            gone.append(dict(i=i, id=ob["id"], kind=ob["kind"], xyz=[ob["x"], ob["y"], ob["z"]], landmark=hit))
    _reindex(lay, keep)
    return gone


def _reindex(lay, keep):
    objs = lay["objects"]
    new = {i: j for j, i in enumerate(keep)}
    lay["objects"] = [objs[i] for i in keep]
    lay["obstacles"] = [dict(o, i=new[o["i"]]) for o in lay["obstacles"] if o["i"] in new]


def _clear(lay, geom, TG, pred, band, dclear, tag):
    """v2 clearance loop (fg2.layout_v2.make_layout_v2) on the union centreline for objects with pred(ob) true"""
    C = TG.C
    obs_by_i = {o["i"]: o for o in lay["obstacles"]}
    moves, removed = [], []

    def viol(ob):
        d0, _ = C.dist(np.array([[ob["x"], ob["y"]]]))
        if d0[0] - SM.reach(ob) > dclear + 0.05:
            return math.inf
        X = SM.world_band(ob, TG, band[0], band[1])
        if not len(X):
            return math.inf
        dg = TG.cdist(X[:, 0], X[:, 1])
        near = dg < dclear + 0.15
        if not near.any():
            return float(dg.min())
        d, _ = C.dist(X[near])
        return float(d.min())

    for i, ob in enumerate(lay["objects"]):
        if not pred(ob):
            continue
        dmin = viol(ob)
        if dmin >= dclear:
            continue
        _, k = C.dist(np.array([[ob["x"], ob["y"]]]))
        cx, cy = C.xy[int(k[0])]
        v = np.array([ob["x"] - cx, ob["y"] - cy]); nv = np.linalg.norm(v)
        if nv < 1e-6:
            j = min(int(k[0]), len(C.xy) - 2)
            tt = C.xy[j + 1] - C.xy[j]; tt /= np.linalg.norm(tt) + 1e-12
            v = np.array([-tt[1], tt[0]])
        else:
            v = v / nv
        x0, y0, z0 = ob["x"], ob["y"], ob["z"]
        ok = False
        for st in range(1, int(round(MOVE_MAX / MOVE_STEP)) + 1):
            dx, dy = v * st * MOVE_STEP
            ob["x"] = round(float(x0 + dx), 3); ob["y"] = round(float(y0 + dy), 3)
            ob["z"] = round(float(geom.height(np.array([ob["x"]]), np.array([ob["y"]]))[0]), 3)
            if viol(ob) >= dclear:
                ok = True
                break
        rec = dict(i=i, id=ob["id"], kind=ob["kind"], from_xyz=[x0, y0, z0], d_before=round(dmin, 3), rule=tag)
        if ok:
            rec.update(to_xyz=[ob["x"], ob["y"], ob["z"]], moved_m=round(st * MOVE_STEP, 3))
            moves.append(rec)
            if i in obs_by_i:
                obs_by_i[i].update(x=ob["x"], y=ob["y"], z=ob["z"])
        else:
            ob["x"], ob["y"], ob["z"] = x0, y0, z0
            removed.append(rec)
    if removed:
        gone = {r["i"] for r in removed}
        _reindex(lay, [i for i in range(len(lay["objects"])) if i not in gone])
    worst = math.inf
    for ob in lay["objects"]:
        if pred(ob):
            worst = min(worst, viol(ob))
    return moves, removed, worst


def _sight_hull(lay, q, main, spur, s_j):
    """sight region of landmark q: convex hull of its footprint (8 points at r + 0.2 m) and its route centreline from
    SIGHT_BACK m before its abeam arc to 1 m past it (spur landmarks: the route via the main trail)"""
    def route_pt(s):
        if q["branch"] == "main":
            return main.at(s)[0]
        return spur.at(s)[0] if s >= 0 else main.at(s_j + s)[0]
    pts = [route_pt(s) for s in np.arange(q["s"] - SIGHT_BACK, q["s"] + 1.0 + 1e-9, 0.5)]
    a = np.linspace(0, 2 * math.pi, 8, endpoint=False)
    pts += list(np.stack([q["x"] + (q["r"] + 0.2) * np.cos(a), q["y"] + (q["r"] + 0.2) * np.sin(a)], 1))
    from scipy.spatial import Delaunay
    return Delaunay(np.asarray(pts))


def _sight_clear(lay, lms, main, spur, s_j):
    """remove SOFT objects (vegetation with rendered samples) with any sample at 0.20-1.60 m above its base inside
    a landmark's sight region (the landmark stands in a small clearing seen from the trail)"""
    hulls = [(q["id"], _sight_hull(lay, q, main, spur, s_j)) for q in lms]
    keep, gone = [], []
    for i, ob in enumerate(lay["objects"]):
        hit = None
        if CL.obj_class(ob["kind"], ob["id"], ob["scale"]) != "rigid" and SM.asset(ob["id"]) is not None:
            rr = SM.reach(ob)
            for lid, Hh in hulls:
                lo, hi = Hh.points.min(0) - rr, Hh.points.max(0) + rr
                if not (lo[0] <= ob["x"] <= hi[0] and lo[1] <= ob["y"] <= hi[1]):
                    continue
                X = SM.world(ob, zmin_rel=0.20, zmax_rel=1.60)
                if len(X) and (Hh.find_simplex(X[:, :2]) >= 0).any():
                    hit = lid; break
        if hit is None:
            keep.append(i)
        else:
            gone.append(dict(i=i, id=ob["id"], kind=ob["kind"], xyz=[ob["x"], ob["y"], ob["z"]], landmark=hit))
    _reindex(lay, keep)
    return gone


def make_scene(seed, split=None, use_cache=True):
    split = split or split_of(seed)
    f = os.path.join(SCN_DIR, f"{split}_{seed}.json")
    if use_cache and os.path.exists(f):
        return json.load(open(f))
    # a fresh scene invalidates its derived caches (fg2 rasters / trunk samples / colliders, episodes)
    import glob
    for p in glob.glob(os.path.join(os.environ["FG_ROOT"], "cache", "*_v2", f"{split}_{seed}.npz")) + \
            glob.glob(os.path.join(os.environ["FG_ROOT"], "cache", "raster_v2", f"*_{split}_{seed}.npz")) + \
            [os.path.join(CACHE, "episodes", f"{split}_{seed}.json")]:
        if os.path.exists(p):
            os.remove(p)
    base = make_layout(seed, split=split)
    lay = copy.deepcopy(base)
    geom = LayoutGeom(lay)
    rng = np.random.default_rng([int(seed), 0x1A46])
    lms, rejected, main, spur, s_j, fside = place_landmarks(lay, geom, rng)
    appr = {}
    for q in lms:
        if not q["role"].startswith("fork"):
            appr[q["id"]] = np.round(approach_curve(q, main, spur, s_j), 3).tolist()
    # approaches must not pass through other landmarks: drop landmarks whose footprint is within 0.65 m of another's
    # approach curve (recorded)
    dropped = []
    for q in list(lms):
        for k, a in appr.items():
            if k == q["id"] or q["id"] in dropped:
                continue
            if np.hypot(*(np.asarray(a) - np.array([q["x"], q["y"]])).T).min() < q["r"] + LM_CLEAR:
                dropped.append(q["id"])
    lms = [q for q in lms if q["id"] not in dropped]
    appr = {k: v for k, v in appr.items() if k not in dropped}
    lay["lang_v1"] = dict(version=VERSION, landmarks=lms, approaches=appr, fork=dict(s_j=s_j, side=fside),
                          rejected_slots=rejected, dropped_on_approach=dropped)
    gone1 = _overlap_remove(lay, lms)
    gone_sight = _sight_clear(lay, lms, main, spur, s_j)
    TG = union_grid(lay)
    rig = lambda ob: CL.obj_class(ob["kind"], ob["id"], ob["scale"]) == "rigid"
    tall_soft = lambda ob: (not rig(ob)) and SM.asset(ob["id"]) is not None
    mv1, rm1, w1 = _clear(lay, geom, TG, rig, BAND, D_CLEAR, "rigid")
    mv2, rm2, w2 = _clear(lay, geom, TG, tall_soft, SOFT_BAND, D_SOFT, "soft_camera")
    gone2 = _overlap_remove(lay, lms)
    lay["counts"] = {k: sum(1 for o in lay["objects"] if o["kind"] == k) for k in sorted(set(o["kind"] for o in lay["objects"]))}
    lay["lang_v1"].update(moves=mv1 + mv2, removed=rm1 + rm2, removed_overlap=gone1 + gone2, removed_sight=gone_sight, n_removed_sight=len(gone_sight),
                          n_moved=len(mv1) + len(mv2), n_removed=len(rm1) + len(rm2), n_removed_overlap=len(gone1) + len(gone2),
                          min_rigid_corridor_dist=None if math.isinf(w1) else round(w1, 3),
                          min_soft_corridor_dist=None if math.isinf(w2) else round(w2, 3),
                          base_src_md5=BASE_SRC_MD5, base_patched_md5=PATCHED_MD5,
                          base_md5=hashlib.md5(json.dumps(base, sort_keys=True).encode()).hexdigest(),
                          rules=dict(band=list(BAND), d_clear=D_CLEAR, soft_band=list(SOFT_BAND), d_soft=D_SOFT,
                                     end_ext=END_EXT, spur_ext=SPUR_EXT, lm_clear=LM_CLEAR, lm_sep=LM_SEP, stop_gap=STOP_GAP))
    lay["ground_v2"] = dict(version=VERSION, note="lang_v1 layout (see lay['lang_v1'])", n_moved=len(mv1), n_removed=len(rm1))
    os.makedirs(SCN_DIR, exist_ok=True)
    json.dump(lay, open(f, "w"))
    return lay


if __name__ == "__main__":
    import sys, time
    for a in sys.argv[1:]:
        sd = int(a); t0 = time.time()
        L = make_scene(sd, use_cache=False)
        g = L["lang_v1"]
        print(sd, f"{time.time() - t0:.0f}s landmarks {len(g['landmarks'])} rej {g['rejected_slots']} drop {g['dropped_on_approach']} "
              f"moved {g['n_moved']} removed {g['n_removed']} overlap {g['n_removed_overlap']} sight {g['n_removed_sight']} minrig {g['min_rigid_corridor_dist']} "
              f"minsoft {g['min_soft_corridor_dist']}", [q["desc"] + "/" + q["role"] for q in g["landmarks"]], flush=True)
