"""plot_loco_gantt.py: the K3's part of one loco-hybrid board-in-the-loop course run (k3-rocky; after
sims/forest_dog/board_k3/plot_k3_gantt.py).

  top     one env in sim time: per 20 ms tick, the MPC plan the board ran for it (result JSON board_plans: issued at the
          tick, its board plan_ms; red past the tick = the action latency the run applied), the map updates (board_maps)
          and the student, modelled on the A100 (hatched: not on the board; --lat k3 / k3board 4.6 ms)
  bottom  what the K3 executed, board clock: one row per core (X100 0-7, A100 8-15), from the K3LOCOTRACE lines
          gmpc_serve / emap_serve write to the session's arbiter job log (a plan bar spans every CPU of its server)

usage: plot_loco_gantt.py --res RES.json --trace SESSION.log --out OUT.png [--env 1] [--t0 S] [--win S] [--bwin MS]
       [--title TEXT]"""
import argparse, json, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

TR = re.compile(r"K3LOCOTRACE svc=(\w+) pid=(\d+) st_ms=([\d.]+) en_ms=([\d.]+)(?: t=([-\d.]+))? cpus=([\d,\-]+)(?: cfg=(\S+))?")
COL = {"mpc": "#0072B2", "map": "#009E73", "stu": "#CC79A7", "over": "#D55E00"}
STUDENT_MS = 4.6


def cpus(s):
    out = []
    for p in s.split(","):
        if "-" in p: a, b = map(int, p.split("-")); out += range(a, b + 1)
        elif p: out.append(int(p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True); ap.add_argument("--trace", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--env", type=int, default=1); ap.add_argument("--t0", type=float, default=2.0); ap.add_argument("--win", type=float, default=0.3)
    ap.add_argument("--bwin", type=float, default=400.0, help="board panel window (ms), from the first plan of the run at --t0")
    ap.add_argument("--title", default=None)
    a = ap.parse_args()
    R = json.load(open(a.res)); e = R["results"][a.env]
    tr = [m.groups() for m in map(TR.search, open(a.trace, errors="replace")) if m]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.5), gridspec_kw=dict(height_ratios=[1, 2.2]))

    # ---- top: sim time, one env
    t0, t1 = a.t0, a.t0 + a.win
    rows = {"MPC (board, 8 X100)": 2, "map (board, A100)": 1, "student (modelled, A100)": 0}
    for t, ms, cfg in e.get("board_plans", []):
        if t0 - 0.1 <= t <= t1:
            ok = min(ms, 20.0) / 1e3
            ax1.barh(2, ok, left=t, height=0.6, color=COL["mpc"], edgecolor="k", lw=0.3)
            if ms > 20.0: ax1.barh(2, (ms - 20.0) / 1e3, left=t + 0.02, height=0.35, color=COL["over"], edgecolor="k", lw=0.3, zorder=3)
    for t, ms in e.get("board_maps", []):
        if t0 - 0.1 <= t <= t1: ax1.barh(1, ms / 1e3, left=t, height=0.6, color=COL["map"], edgecolor="k", lw=0.3)
    for t in np.arange(np.ceil(t0 / 0.02) * 0.02, t1, 0.02):
        ax1.barh(0, STUDENT_MS / 1e3, left=t, height=0.6, color="white", edgecolor=COL["stu"], hatch="///", lw=0.6)
        ax1.axvline(t, color="0.85", lw=0.5, zorder=0)
    ax1.set_yticks(list(rows.values())); ax1.set_yticklabels(list(rows.keys())); ax1.set_xlim(t0, t1)
    ax1.set_xlabel("sim time (s); grid = 20 ms control ticks; red = plan time past its tick (applied as action latency)")
    bp = [p[1] for p in e.get("board_plans", [])]
    ax1.set_title(f"env {a.env} (level {e.get('level')}): {len(bp)} plans, board plan_ms median {np.median(bp):.1f} p99 {np.percentile(bp, 99):.1f};"
                  f" {len(e.get('board_maps', []))} map updates" if bp else f"env {a.env}", fontsize=10)

    # ---- bottom: board clock, per core
    mp = [(float(s), float(en), cpus(c), cfg) for svc, _, s, en, t, c, cfg in tr if svc == "mpc" and t is not None and float(t) >= a.t0]
    if mp:
        b0 = mp[0][0]; b1 = b0 + a.bwin
        for svc, _, s, en, t, c, cfg in tr:
            s, en = float(s), float(en)
            if en < b0 or s > b1: continue
            for cpu in cpus(c):
                ax2.barh(cpu, en - s, left=s - b0, height=0.7, color=COL[svc], edgecolor="k", lw=0.3)
        ax2.set_xlim(0, a.bwin)
    ax2.set_yticks(range(16)); ax2.set_yticklabels([f"X100 {i}" if i < 8 else f"A100 {i}" for i in range(16)]); ax2.set_ylim(15.6, -0.6)
    ax2.axhline(7.5, color="k", lw=0.8)
    ax2.set_xlabel("board time (ms; CLOCK_MONOTONIC, from the first plan at sim t >= t0); the envs share one plan server, so plans come in turn")
    ax2.set_title("what the K3 executed (K3LOCOTRACE)", fontsize=10)
    ax2.legend(handles=[Patch(color=COL["mpc"], label="gmpc plan (gmpc_serve)"), Patch(color=COL["map"], label="map update (emap_serve)"),
                        Patch(color=COL["over"], label="plan time past the 20 ms tick"),
                        Patch(facecolor="white", edgecolor=COL["stu"], hatch="///", label="student (modelled, not on the board)")],
               loc="lower right", fontsize=8)
    fig.suptitle(a.title or f"{a.res.split('/')[-1]}", fontsize=11)
    fig.tight_layout(); fig.savefig(a.out, dpi=130)
    print(a.out)


if __name__ == "__main__":
    main()
