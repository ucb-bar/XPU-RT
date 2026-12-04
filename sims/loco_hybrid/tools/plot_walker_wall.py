#!/usr/bin/env python3
"""plot_walker_wall.py --trace serve.err --out OUT.png [--t0 S --win S]: the walker's executed entries twice -
top in virtual (sim) time (st_ms/en_ms, as plot_walker_gantt), bottom in real board time (wst_ms/wen_ms, wall clock).
The wall axis cuts only the stretches where the board is idle while Isaac steps the physics between windows (no entry
running), so every bar keeps its true wall duration and work done while sim time was frozen stays visible."""
import re, argparse, collections, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
ap = argparse.ArgumentParser(); ap.add_argument("--trace", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--t0", type=float, default=0.0); ap.add_argument("--win", type=float, default=0.5); ap.add_argument("--title", default="")
ap.add_argument("--tick-ms", type=float, default=20.0); a = ap.parse_args()
COL = {"stu": "#CC79A7", "map": "#009E73", "mpc": "#0072B2", "da2": "#E69F00"}
LAB = {"stu": "student", "map": "elevation map", "mpc": "gmpc MPC", "da2": "Depth Anything V2"}
E = []
for l in open(a.trace):
    m = re.match(r"K3MMTRACE win=(\d+) ep=\d+ node=(\S+) group=\S+ st_ms=([\d.]+) en_ms=([\d.]+) cpus=(\S+) .*wst_ms=([\d.]+) wen_ms=([\d.]+)", l)
    if m: E.append(dict(node=m[2], vs=float(m[3]), ve=float(m[4]), cpus=[int(c) for c in m[5].split(",")], ws=float(m[6]), we=float(m[7])))
T = a.tick_ms; lo, hi = a.t0 * 1e3, (a.t0 + a.win) * 1e3
# window k's wall offset (wall - virtual) from the entries that start inside it
off = collections.defaultdict(list)
for e in E: off[int(e["vs"] // T)].append(e["ws"] - e["vs"])
K = sorted(off); offk = {k: float(np.min(off[k])) for k in K}
# host gaps between windows: [close of k, open of k+1] in wall time; cut the part with no entry running
busy = sorted((e["ws"], e["we"]) for e in E)
def covered_until(t0, t1):
    """the latest wall time in [t0, t1] still covered by a running entry chain starting at or before t0"""
    end = t0
    for s, f in busy:
        if s <= end and f > end: end = min(f, t1)
    return end
cuts = []   # (wall_from, wall_to)
for k in K:
    if k + 1 in offk:
        c, o = (k + 1) * T + offk[k], (k + 1) * T + offk[k + 1]
        if o > c:
            b = covered_until(c, o)
            if o - b > 0.05: cuts.append((b, o))
cuts.sort()
def wmap(t):
    return t - sum(max(0.0, min(t, y) - x) for x, y in cuts)
wlo = wmap(lo + offk.get(int(lo // T), 0.0)); whi_k = int(hi // T) - 1
whi = wmap(hi + offk.get(min(whi_k + 1, K[-1]), 0.0))
fig, axs = plt.subplots(2, 1, figsize=(19, 12.5))
def draw(ax, key, x0, x1):
    for e in E:
        s, f = key(e)
        if f < x0 or s > x1: continue
        for c in e["cpus"]:
            ax.barh(c, f - s, left=s, height=0.8, color=COL.get(e["node"], "0.5"), edgecolor="k" if e["node"] == "da2" else "none", linewidth=0.2)
    ax.set_xlim(x0, x1); ax.set_ylim(-0.6, 15.6); ax.invert_yaxis(); ax.axhline(7.5, color="k", lw=0.8)
    ax.set_yticks(range(16)); ax.set_yticklabels([f"X100 #{i}" for i in range(8)] + [f"A100 #{i}" for i in range(8, 16)], fontsize=8)
draw(axs[0], lambda e: (e["vs"], e["ve"]), lo, hi)
for k in np.arange(lo, hi + 1e-6, T): axs[0].axvline(k, color="k", ls="--", lw=0.6)
axs[0].set_title("Executed on the K3, virtual clock (sim time) - what the Isaac run saw", loc="left", fontsize=11)
axs[0].set_xlabel("ms of sim time (dashed = 20 ms windows)")
draw(axs[1], lambda e: (wmap(e["ws"]), wmap(e["we"])), wlo, whi)
for k in np.arange(wlo, whi + 1e-6, T): axs[1].axvline(k, color="k", ls="--", lw=0.6)   # a real 50 Hz board's ticks
for x, y in cuts:
    xm = wmap(x)
    if wlo <= xm <= whi: axs[1].axvline(xm, color="red", lw=1.2, alpha=0.7)
for k in K:   # window opens, in the cut wall axis: a marker on top so it doesn't hide the 20 ms grid
    x = wmap(k * T + offk[k])
    if wlo <= x <= whi: axs[1].plot([x], [-0.55], marker="v", color="red", ms=7, clip_on=False)
axs[1].set_title("Same entries, real board time (wall clock): black dashed = every 20 ms of real time (a real 50 Hz tick), red line = idle host wait cut out (Isaac physics step, board doing nothing), red marker = a sim window opens", loc="left", fontsize=11)
axs[1].set_xlabel("ms of real board time, idle host waits removed (dashed every 20 ms)")
def dur(n, key):
    v = [key(e) for e in E if e["node"] == n]; return np.percentile(v, 50) if v else float("nan")
st = ", ".join(f"{n}: virtual p50 {dur(n, lambda e: e['ve'] - e['vs']):.1f} / wall p50 {dur(n, lambda e: e['we'] - e['ws']):.1f} ms"
               for n in ("stu", "mpc", "map") if any(e["node"] == n for e in E))
fig.suptitle(f"{a.title}\nentry durations over the whole run: {st}", x=0.01, ha="left", fontsize=12)
fig.legend(handles=[Patch(color=COL[k], label=LAB[k]) for k in COL], loc="upper right", ncol=4, fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig(a.out, dpi=100); print("wrote", a.out, "|", st, f"| cuts {len(cuts)}")
