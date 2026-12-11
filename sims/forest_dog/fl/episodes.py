"""Episodes of forest_ground_lang_v1 (PREDECLARE sections 3-5): per trail seed, two episodes per task family.

episodes(seed, split) -> list of dicts, cached in cache/lang_v1/episodes/<split>_<seed>.json. Each episode:
  family (goto | follow | fork), ep (0 | 1), target (landmark id), branch (fork), instruction (+ held-out phrasings on
  test trails), route (polyline the expert follows, 0.25 m), spawn_s (route arc of the nominal spawn), s_end (route
  arc where the expert stops / the fork route ends), start view (in_view, area_px, salience rank of the target and of
  every landmark), approach visibility of the target, distractors.
Draws: rng = default_rng([seed, family index, 0x1A5E]) for targets / spawns / phrasings; the spawn noise of rep r is
drawn at run time from default_rng([seed, family index, ep, r, 163]) (spawn_pose()).
Target eligibility: readable (vis.READ_PX) from at least one pose of its approach (route poses every 0.5 m from the
spawn to the stop, heading = route tangent; fork markers: from the spawn to the route point nearest the marker).
"""
import json, math, os
import numpy as np

from . import CACHE
from . import instructions as INS
from .layout_lang import Poly, bezier, make_scene, split_of, union_grid, corridor_polys, dense
from .vis import Occ

EP_DIR = os.path.join(CACHE, "episodes")
FAMILIES = ("goto", "follow", "fork")
FORK_ROUTE = 16.0


def branch_route(lay, b, s_end):
    t, sp = lay["trail"], lay["spur"]
    main = Poly(np.stack([t["x"], t["y"]], 1))
    if b == "main":
        k = main.s <= s_end
        xy = np.concatenate([main.xy[k], [main.at(s_end)[0]]])
        return xy
    spur = Poly(np.stack([sp["x"], sp["y"]], 1))
    s_j = lay["lang_v1"]["fork"]["s_j"]
    a = main.xy[main.s <= s_j - 1.5]
    c = bezier(main.at(s_j - 1.5)[0], main.at(s_j)[0], spur.at(1.5)[0], 0.25)
    k = (spur.s > 1.5) & (spur.s <= s_end)
    return np.concatenate([a, c, spur.xy[k], [spur.at(s_end)[0]]])


def route_for(lay, fam, q=None, branch=None):
    if fam == "fork":
        return branch_route(lay, branch, FORK_ROUTE + (lay["lang_v1"]["fork"]["s_j"] if branch == "main" else 0.0))
    if fam == "follow":
        return branch_route(lay, q["branch"], q["s"])
    ap = np.asarray(lay["lang_v1"]["approaches"][q["id"]])
    r = branch_route(lay, q["branch"], q["s"] - 3.0)
    return np.concatenate([r[:-1], ap])


def resample(xy, step=0.25):
    P = Poly(xy)
    ss = np.arange(0, P.L + 1e-9, step)
    if ss[-1] < P.L - 1e-6:
        ss = np.append(ss, P.L)
    return np.stack([np.interp(ss, P.s, P.xy[:, 0]), np.interp(ss, P.s, P.xy[:, 1])], 1)


def poses_along(route, s0, s1, step=0.5):
    P = Poly(route)
    out = []
    for s in np.arange(s0, s1 + 1e-9, step):
        c, t, _ = P.at(s)
        out.append((float(s), float(c[0]), float(c[1]), math.atan2(t[1], t[0])))
    return out


def spawn_pose(ep, seed, rep):
    """nominal spawn on the route at spawn_s with the v2 C163-style noise: arc +-0.1 m, lateral +-0.05 m, yaw +-1 deg"""
    fi = FAMILIES.index(ep["family"])
    g = np.random.default_rng([int(seed), fi, int(ep["ep"]), int(rep), 163])
    P = Poly(np.asarray(ep["route"]))
    s = ep["spawn_s"] + g.uniform(-0.1, 0.1)
    c, t, n = P.at(s)
    xy = c + g.uniform(-0.05, 0.05) * n
    return float(xy[0]), float(xy[1]), math.atan2(t[1], t[0]) + g.uniform(-math.pi / 180, math.pi / 180)


def _vis_stats(occ, lid, route, s0, s1):
    ps = poses_along(route, s0, s1)
    V = [occ.view(lid, (x, y, h)) for _, x, y, h in ps]
    area = [v["area_px"] for v in V]
    first = next((ps[i][0] for i, v in enumerate(V) if v["in_view"]), None)
    last10 = [v["in_view"] for (s, _, _, _), v in zip(ps, V) if s >= s1 - 10.0]
    return dict(max_area_px=round(max(area), 1), readable_any=bool(max(area) >= 400.0),
                first_in_view_s=None if first is None else round(first - s0, 2),
                in_view_frac_last10=round(float(np.mean(last10)), 3) if last10 else 0.0,
                d_first_in_view=None if first is None else round(float(np.hypot(*(np.array(ps[[p[0] for p in ps].index(first)][1:3]) - np.array([occ.lms[lid]["x"], occ.lms[lid]["y"]])))), 2))


def build(seed, split=None, use_cache=True):
    split = split or split_of(seed)
    f = os.path.join(EP_DIR, f"{split}_{seed}.json")
    if use_cache and os.path.exists(f):
        return json.load(open(f))
    lay = make_scene(seed, split)
    TG = union_grid(lay)
    g = lay["lang_v1"]
    lms = {q["id"]: q for q in g["landmarks"]}
    occ = Occ(lay, TG, np.concatenate([dense(p, 0.5) for p in corridor_polys(lay)]))
    test = split.startswith("test")
    s_j = g["fork"]["s_j"]
    eps, notes = [], []
    for fi, fam in enumerate(FAMILIES):
        rng = np.random.default_rng([int(seed), fi, 0x1A5E])
        specs = []
        if fam == "fork":
            mk = {q["branch"]: q for q in g["landmarks"] if q["role"].startswith("fork")}
            if len(mk) < 2:
                notes.append(f"fork: {len(mk)} marker(s), no fork episodes"); continue
            order = ["main", "spur"] if rng.random() < 0.5 else ["spur", "main"]
            for e, b in enumerate(order):
                route = resample(route_for(lay, fam, branch=b))
                P = Poly(route)
                sp = max(0.5, s_j - float(rng.uniform(8.0, 12.0)))
                s_mk = P.nearest([mk[b]["x"], mk[b]["y"]])[0]
                vs = _vis_stats(occ, mk[b]["id"], route, sp, s_mk)
                if not vs["readable_any"]:
                    notes.append(f"fork: marker {mk[b]['id']} {mk[b]['desc']} not readable on its approach "
                                 f"(max {vs['max_area_px']} px), no episode")
                    continue
                specs.append(dict(target=mk[b]["id"], branch=b, route=route, spawn_s=sp, s_end=P.L, s_vis_end=s_mk))
        else:
            if fam == "goto":
                cand = [q for q in g["landmarks"] if q["role"] in ("side", "goal")]
            else:
                cand = [q for q in g["landmarks"] if q["role"] == "side" and q["branch"] == "main" and q["s"] < s_j - 3.0]
            rng.shuffle(cand)
            ok = []
            for q in cand:
                route = resample(route_for(lay, fam, q))
                P = Poly(route)
                vs = _vis_stats(occ, q["id"], route, 0.5, P.L)
                if vs["readable_any"]:
                    ok.append((q, route, vs))
                else:
                    notes.append(f"{fam}: {q['id']} {q['desc']} not readable on its approach (max {vs['max_area_px']} px)")
            if fam == "follow":       # ep 0 prefers a target with an attribute distractor passed before it
                def passed(q):
                    return any(p["role"] == "side" and p["branch"] == "main" and p["s"] < q["s"] and
                               (p["kind"] == q["kind"] or (p["colour"] is not None and p["colour"] == q["colour"]))
                               for p in g["landmarks"])
                ok.sort(key=lambda z: not passed(z[0]))
            for e, (q, route, vs) in enumerate(ok[:2]):
                P = Poly(route)
                if fam == "goto" and e == 1:
                    s_t = P.nearest([q["x"], q["y"]])[0]
                    sp = max(0.5, s_t - float(rng.uniform(8.0, 16.0)))
                else:
                    sp = 0.5
                specs.append(dict(target=q["id"], route=route, spawn_s=sp, s_end=P.L, s_vis_end=P.L))
            if len(ok) < 2:
                notes.append(f"{fam}: {len(ok)} eligible target(s)")
        for e, sp_ in enumerate(specs):
            q = lms[sp_["target"]]
            route = sp_["route"]
            P = Poly(route)
            c, t, _ = P.at(sp_["spawn_s"])
            pose0 = (float(c[0]), float(c[1]), math.atan2(t[1], t[0]))
            SV = occ.scene_view(pose0)
            tv = SV[q["id"]]
            vs = _vis_stats(occ, q["id"], route, sp_["spawn_s"], sp_["s_vis_end"])
            attr = [p["id"] for p in g["landmarks"] if p["id"] != q["id"] and
                    (p["kind"] == q["kind"] or (p["colour"] is not None and p["colour"] == q["colour"]))]
            ins = INS.make(fam, q["kind"], q["colour"], rng, test=test)
            ep = dict(seed=int(seed), split=split, family=fam, ep=e, target=q["id"], target_desc=q["desc"],
                      branch=sp_.get("branch"), route=np.round(route, 3).tolist(), spawn_s=round(sp_["spawn_s"], 3),
                      s_end=round(sp_["s_end"], 3), route_len=round(sp_["s_end"] - sp_["spawn_s"], 3),
                      target_dist_start=round(math.hypot(q["x"] - pose0[0], q["y"] - pose0[1]), 2),
                      start_view=dict(target_in_view=tv["in_view"], target_area_px=tv["area_px"], target_rank=tv.get("rank"),
                                      n_in_view=sum(v["in_view"] for v in SV.values()),
                                      most_salient=(min((k for k in SV if SV[k].get("rank") == 1), default=None)),
                                      views={k: dict(in_view=v["in_view"], area_px=v["area_px"], rank=v.get("rank")) for k, v in SV.items()}),
                      approach_vis=vs, distractors=dict(n_landmarks=len(g["landmarks"]) - 1, attribute=attr,
                                                        n_attribute=len(attr),
                                                        n_attr_in_view_start=sum(SV[a]["in_view"] for a in attr)),
                      **ins)
            eps.append(ep)
    out = dict(seed=int(seed), split=split, episodes=eps, notes=notes)
    os.makedirs(EP_DIR, exist_ok=True)
    json.dump(out, open(f, "w"))
    return out


if __name__ == "__main__":
    import sys, time
    for a in sys.argv[1:]:
        t0 = time.time()
        E = build(int(a), use_cache=False)
        print(a, f"{time.time() - t0:.0f}s", len(E["episodes"]), "episodes", E["notes"], flush=True)
        for e in E["episodes"]:
            print("  ", e["family"], e["ep"], e["target_desc"], e["branch"], "| L", e["route_len"], "| start in view",
                  e["start_view"]["target_in_view"], "rank", e["start_view"]["target_rank"], "n_in_view", e["start_view"]["n_in_view"],
                  "| appr", e["approach_vis"], "|", e["instruction"], flush=True)
