"""Top-down map of a forest_ground_lang_v1 scene / episode: centrelines (main, spur), corridor, rigid (brown) and
soft (green) rendered samples at 0.10-1.2 m, landmarks (drawn footprint samples in their colour, labelled with id and
description), approach curves, removed objects (sight / overlap, x), episode route, spawn, stop region, and optional
kinsim / Isaac trajectories from jsonl files.
python -m fl.topdown <seed> <out.png> [--family goto --ep 0] [--runs a.jsonl,b.jsonl] [--window x0,x1,y0,y1]"""
import argparse, json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fl  # noqa
from fg2 import classes as CL, samples as SM
from .layout_lang import make_scene, union_grid, split_of
from .episodes import build as build_eps, spawn_pose
from . import props as PR
from .task import R_GOTO, R_FOLLOW


def draw(seed, out, family=None, ep_i=None, runs=None, window=None, title_extra=""):
    lay = make_scene(seed, split_of(seed)); TG = union_grid(lay)
    g = lay["lang_v1"]
    fig, ax = plt.subplots(figsize=(16, 12))
    t, sp = lay["trail"], lay["spur"]
    for tr, nm in ((t, "main"), (sp, "spur")):
        xy = np.stack([tr["x"], tr["y"]], 1)
        ax.plot(xy[:, 0], xy[:, 1], "k-", lw=0.8)
        d = np.gradient(xy, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); n = np.stack([-d[:, 1], d[:, 0]], 1)
        w = np.asarray(tr["w"])[:, None] / 2
        for sg in (-1, 1):
            q = xy + sg * w * n; ax.plot(q[:, 0], q[:, 1], color="0.6", lw=0.5)
    allx = np.concatenate([t["x"], sp["x"]]); ally = np.concatenate([t["y"], sp["y"]])
    for ob in lay["objects"]:
        if SM.asset(ob["id"]) is None:
            continue
        d0 = TG.cdist(np.array([ob["x"]]), np.array([ob["y"]]))[0]
        if d0 - SM.reach(ob) > 6.0:
            continue
        X = SM.world_band(ob, TG, 0.10, 1.2)
        if len(X):
            X = X[:: max(1, len(X) // 800)]
            cl = CL.obj_class(ob["kind"], ob["id"], ob["scale"])
            ax.scatter(X[:, 0], X[:, 1], s=0.3, c=("tab:brown" if cl == "rigid" else "tab:green"), alpha=0.4, lw=0)
    for r in g.get("removed_sight", []) + g.get("removed_overlap", []):
        ax.plot(r["xyz"][0], r["xyz"][1], "x", color="0.5", ms=3)
    for k, a in g["approaches"].items():
        a = np.asarray(a); ax.plot(a[:, 0], a[:, 1], ":", color="tab:purple", lw=0.8)
    for q in g["landmarks"]:
        P, _ = PR.world_samples(q, 0.04)
        col = PR.COLOURS.get(q["colour"], (0.3, 0.3, 0.3))
        ax.scatter(P[:, 0], P[:, 1], s=2, color=col, edgecolors="k", linewidths=0.1)
        ax.add_patch(plt.Circle((q["x"], q["y"]), q["r"], fill=False, color="k", lw=0.5))
        ax.text(q["x"] + 0.3, q["y"] + 0.3, f"{q['id']} {q['desc']}\n({q['role']})", fontsize=7, clip_on=True,
                bbox=dict(fc="white", alpha=0.7, lw=0))
    ttl = f"forest_ground_lang_v1 {lay['split']} {seed}: {len(g['landmarks'])} landmarks, fork s_j {g['fork']['s_j']:.1f} m"
    if family is not None:
        E = build_eps(seed, lay["split"])
        ep = next(e for e in E["episodes"] if e["family"] == family and e["ep"] == ep_i)
        R = np.asarray(ep["route"]); ax.plot(R[:, 0], R[:, 1], "-", color="tab:blue", lw=2, alpha=0.6, label="expert route")
        for rep in (0, 1):
            x, y, h = spawn_pose(ep, seed, rep)
            ax.arrow(x, y, 0.8 * math.cos(h), 0.8 * math.sin(h), width=0.08, color="tab:blue")
        q = next(p for p in g["landmarks"] if p["id"] == ep["target"])
        if family == "goto":
            ax.add_patch(plt.Circle((q["x"], q["y"]), q["r"] + R_GOTO, fill=False, color="tab:red", lw=1.5, ls="--"))
        elif family == "follow":
            ax.add_patch(plt.Circle(tuple(q["abeam"]), R_FOLLOW, fill=False, color="tab:red", lw=1.5, ls="--"))
        ttl += f"\n{family}:{ep_i} target {q['id']} ({ep['target_desc']}) | \"{ep['instruction']}\" | start in view " \
               f"{ep['start_view']['target_in_view']} rank {ep['start_view']['target_rank']}"
        if window is None:
            pad = 6.0
            xs = np.concatenate([R[:, 0], [q["x"]]]); ys = np.concatenate([R[:, 1], [q["y"]]])
            s0 = int(ep["spawn_s"] / 0.25)
            xs, ys = np.concatenate([xs[s0:], [q["x"]]]), np.concatenate([ys[s0:], [q["y"]]])
            window = (xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad)
    for f in (runs or []):
        for line in open(f):
            r = json.loads(line)
            if r.get("trail_seed") != seed or (family is not None and (r.get("family") != family or r.get("ep") != ep_i)):
                continue
            T = np.array([[p[1], p[2]] for p in r["traj"]])
            if len(T):
                ax.plot(T[:, 0], T[:, 1], "-", lw=1.2, label=f"{r.get('mode', r.get('sim'))} {r.get('arm', '')} rep{r['rep']}: {r['outcome']}")
    if window is not None:
        ax.set_xlim(window[0], window[1]); ax.set_ylim(window[2], window[3])
    ax.set_aspect("equal"); ax.set_title(ttl + title_extra, fontsize=9)
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int); ap.add_argument("out")
    ap.add_argument("--family", default=None); ap.add_argument("--ep", type=int, default=0)
    ap.add_argument("--runs", default=""); ap.add_argument("--window", default=None)
    a = ap.parse_args()
    w = tuple(float(v) for v in a.window.split(",")) if a.window else None
    draw(a.seed, a.out, a.family, a.ep, [f for f in a.runs.split(",") if f], w)
