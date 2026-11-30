"""Top-down validation map of a forest_ground_v2 trail: centreline and 0.40 m corridor, rigid / soft rendered samples
in the body band, collider shells (outline of their triangles' xy), objects moved by the clearance rule (old -> new),
people placement (V given) and optional trajectories from a jsonl.
python -m fg2.topdown <seed> <out.png> [--V 0.8] [--runs file.jsonl] [--window s0,s1]"""
import argparse, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import BAND, D_CLEAR
from .layout_v2 import make_layout_v2, trail_grid
from . import classes as CL, samples as SM, colliders as FGC, raster_v2 as RV, people_v2 as PV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int); ap.add_argument("out"); ap.add_argument("--V", type=float, default=0.8)
    ap.add_argument("--runs", default=None); ap.add_argument("--window", default=None)
    a = ap.parse_args()
    lay = make_layout_v2(a.seed); TG = trail_grid(lay); C = TG.C
    xy = np.asarray(lay["trail"]["x"]), np.asarray(lay["trail"]["y"])
    fig, ax = plt.subplots(figsize=(16, 11))
    ax.plot(*xy, "k-", lw=0.8, label="centreline")
    t = np.stack(xy, 1); d = np.gradient(t, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); n = np.stack([-d[:, 1], d[:, 0]], 1)
    for sg in (-1, 1):
        q = t + sg * D_CLEAR * n; ax.plot(q[:, 0], q[:, 1], "k:", lw=0.6)
    w = np.asarray(lay["trail"]["w"])[:, None] / 2
    for sg in (-1, 1):
        q = t + sg * w * n; ax.plot(q[:, 0], q[:, 1], color="0.6", lw=0.5)
    # samples in the band
    for ob in lay["objects"]:
        cl = CL.obj_class(ob["kind"], ob["id"], ob["scale"])
        if ob["kind"] in ("groundcover", "litter"):
            continue
        d0 = TG.cdist(np.array([ob["x"]]), np.array([ob["y"]]))[0]
        if d0 - SM.reach(ob) > 6.0:
            continue
        X = SM.world_band(ob, TG, BAND[0], BAND[1])
        if len(X):
            X = X[:: max(1, len(X) // 1500)]
            ax.scatter(X[:, 0], X[:, 1], s=0.3, c=("tab:brown" if cl == "rigid" else "tab:green"), alpha=0.5, lw=0)
    # collider shells (vertex cloud, thinned)
    B = FGC.build(lay)
    V = B["verts"][:: max(1, len(B["verts"]) // 60000)]
    ax.scatter(V[:, 0], V[:, 1], s=0.2, c="red", alpha=0.25, lw=0, label="collider shell vertices")
    for m in lay["ground_v2"]["moves"]:
        ax.annotate("", xy=m["to_xyz"][:2], xytext=m["from_xyz"][:2], arrowprops=dict(arrowstyle="->", color="magenta", lw=1.5))
        ax.text(*m["to_xyz"][:2], f" {m['kind']} {m['moved_m']}m", color="magenta", fontsize=7)
    for m in lay["ground_v2"]["removed"]:
        ax.plot(*m["from_xyz"][:2], "mx", ms=10)
    pf = RV.Field(RV.raster(lay, "person"))
    ppl = PV.place_people_v2([tuple(p) for p in np.stack(xy, 1)[::4]], 1000 + a.seed, a.V, pf)
    for p in ppl:
        if p.kind == "walk":
            P = np.asarray(p.path); ax.plot(P[:, 0], P[:, 1], "b-", lw=1.5); ax.plot(*P[0], "bo", ms=4)
            ax.text(*P[0], f" {p.role} t_go={p.t_go:.1f}s gap={p.gap:.1f}m", color="b", fontsize=7)
        else:
            ax.plot(*p.xy, "bs", ms=6); ax.text(*p.xy, " stand", color="b", fontsize=7)
    if a.runs:
        for line in open(a.runs):
            r = json.loads(line)
            if r.get("trail_seed") != a.seed:
                continue
            T = np.array([(q[1], q[2]) for q in r["traj"]])
            if len(T):
                ax.plot(T[:, 0], T[:, 1], "-", lw=1, label=f"{r['arm']} r{r['rep']} V{r.get('speed')} p{r.get('people')} {r['outcome']}")
    if a.window:
        s0, s1 = map(float, a.window.split(","))
        k0, k1 = int(s0 / 0.25), int(s1 / 0.25)
        P = t[k0:k1]; ax.set_xlim(P[:, 0].min() - 3, P[:, 0].max() + 3); ax.set_ylim(P[:, 1].min() - 3, P[:, 1].max() + 3)
    else:
        ax.set_xlim(t[:, 0].min() - 7, t[:, 0].max() + 7); ax.set_ylim(t[:, 1].min() - 7, t[:, 1].max() + 7)
    ax.set_aspect("equal"); ax.legend(loc="upper right", fontsize=7, markerscale=10)
    g = lay["ground_v2"]
    ax.set_title(f"forest_ground_v2 {lay['split']} {a.seed}: rigid (brown) / soft (green) rendered samples in {BAND[0]}-{BAND[1]} m, "
                 f"collider shells (red), corridor +-{D_CLEAR} m (dotted), moved {g['n_moved']} removed {g['n_removed']} (magenta), "
                 f"people for V={a.V} (blue)", fontsize=9)
    fig.tight_layout(); fig.savefig(a.out, dpi=110)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
