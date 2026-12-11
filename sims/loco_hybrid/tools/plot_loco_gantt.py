"""plot_loco_gantt.py: modelled vs executed K3 schedule of one loco-hybrid board-in-the-loop run (k3-rocky; the layout of
sims/forest_dog/board_k3/plot_k3_gantt.py). Run with ONE env: the board serves one robot.

  top     modelled: the run's plan / map events at their sim times with the --lat k3 durations (gmpc on 8 X100, K3_MS
          of isaac_hybrid.py; map 1.38 ms = emap 106x60 / 101 cells on 4 A100, ModelBlaster notes/k3_rocky REPORT 3b)
  bottom  executed on the K3: the K3LOCOTRACE lines gmpc_serve / emap_serve wrote to the session's arbiter job log
          (board durations and CPUs; a plan at its t, a map update at the sim time the result JSON's board_maps gives it)
Both: the student is not on the board; it is drawn hatched, modelled (4.6 ms, fp16 2-step transformer on 8 A100 cores),
after the tick's map update. Sim time = K3 virtual time (the sim pauses while the board works). The part of a plan past
its 20 ms period is drawn dark: the run applied it as action latency.

usage: plot_loco_gantt.py --res RES.json --trace SESSION.log --out OUT.png [--env 0] [--t0 S] [--win S] [--title T]"""
import argparse, json, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

TR = re.compile(r"K3LOCOTRACE svc=(\w+) pid=\d+ st_ms=([\d.]+) en_ms=([\d.]+)(?: t=([-\d.]+))? cpus=([\d,]+)(?: cfg=(\S+))?")
COL = {"stu": "#CC79A7", "mpc": "#0072B2", "map": "#009E73", "over": "#D55E00"}
LAB = {"stu": "diffusion student (legs; modelled, not on the board)", "mpc": "gmpc sampling MPC (gmpc_serve)",
       "map": "elevation map (emap_serve)", "over": "MPC plan past its 20 ms period"}
PERIOD, STU_MS, MAP_MS, STU_CPUS = 20.0, 4.6, 1.38, list(range(8, 16))
K3_MS = {(256, 25, 4): 26.0, (256, 25, 2): 13.3, (512, 25, 4): 48.6, (512, 16, 2): 16.3, (2048, 25, 4): 183.0}


def k3_ms(cfg):
    N, H, D = (int(x[1:]) for x in cfg.split("_"))
    return K3_MS.get((N, H, D), 26.0 * (N + 1) * H * D / (257 * 25 * 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--res", required=True); ap.add_argument("--trace", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--env", type=int, default=0); ap.add_argument("--t0", type=float, default=1.0); ap.add_argument("--win", type=float, default=3.0)
    ap.add_argument("--title", default="XPU-RT loco-hybrid closed loop on the K3 (board in the loop: MPC + map), Isaac course")
    a = ap.parse_args()
    lo, hi = a.t0 * 1e3, (a.t0 + a.win) * 1e3
    R = json.load(open(a.res)); e = R["results"][a.env]
    tr = [m.groups() for m in map(TR.search, open(a.trace, errors="replace")) if m]
    mpc = [(float(t) * 1e3, float(en) - float(s), [int(c) for c in cc.split(",")], cfg) for svc, s, en, t, cc, cfg in tr if svc == "mpc"]
    maps_tr = [(float(en) - float(s), [int(c) for c in cc.split(",")]) for svc, s, en, t, cc, cfg in tr if svc == "map"]
    bmaps = e.get("board_maps", [])
    if len(maps_tr) != len(bmaps):
        print(f"warning: {len(maps_tr)} map trace lines vs {len(bmaps)} board_maps (more than one env?): map times by order")
    mapcpus = maps_tr[0][1] if maps_tr else [12, 13, 14, 15]
    maps = [(t * 1e3, d, c) for (t, _), (d, c) in zip(bmaps, maps_tr)]
    ticks = sorted({round(t / PERIOD) * PERIOD for t, *_ in mpc} | {t for t, *_ in maps} |
                   {k * PERIOD for k in range(int(lo // PERIOD), int(hi // PERIOD) + 1)})
    t_end = 1e3 * e["t"]
    mapdur = {round(t): d for t, d, _ in maps}

    def bars(model):
        B = []                                     # (kind, start, end, cpus)
        for t, d, cc, cfg in mpc:
            d = k3_ms(cfg) if model else d
            B.append(("mpc", t, t + min(d, PERIOD), cc))
            if d > PERIOD: B.append(("over", t + PERIOD, t + d, cc))
        for t, d, cc in maps:
            B.append(("map", t, t + (MAP_MS if model else d), cc))
        for t in ticks:
            if t <= t_end:
                m = (MAP_MS if model else mapdur.get(round(t), 0.0)) if round(t) in mapdur else 0.0
                B.append(("stu", t + m, t + m + STU_MS, STU_CPUS))
        return B

    def busy(B, cpus):
        s = sum((min(en, hi) - max(b, lo)) * len([c for c in cc if c in cpus]) for k, b, en, cc in B if k != "stu" and en > lo and b < hi)
        return 100 * s / ((hi - lo) * len(cpus))

    nplan = len(mpc); miss_mpc = sum(d > PERIOD for _, d, _, _ in mpc); miss_map = sum(d > 100.0 for d, _ in maps_tr)
    pl = sorted(d for _, d, _, _ in mpc)
    med = pl[len(pl) // 2] if pl else 0; p99 = pl[min(len(pl) - 1, int(0.99 * len(pl)))] if pl else 0
    rows = [f"X100 #{i}" for i in range(8)] + [f"A100 #{i}" for i in range(8, 16)]
    fig, axs = plt.subplots(2, 1, figsize=(16, 10.5), sharex=True)
    for ax, model, name in ((axs[0], True, "Modelled (--lat k3: REPORT timings)"), (axs[1], False, "Executed on the K3 (K3LOCOTRACE)")):
        B = bars(model)
        for k, b, en, cc in B:
            if en < lo or b > hi: continue
            for c in cc:
                if k == "stu":
                    ax.barh(c, en - b, left=b - lo, height=0.84, color="white", edgecolor=COL[k], hatch="////", linewidth=0.5)
                elif k == "over":                       # on top of the next plan, half height
                    ax.barh(c, en - b, left=b - lo, height=0.42, color=COL[k], edgecolor="white", linewidth=0.3, zorder=3)
                else:
                    ax.barh(c, en - b, left=b - lo, height=0.84, color=COL[k], edgecolor="white", linewidth=0.4)
        ax.axhline(7.5, color="#9e9e9e", lw=1.0)
        for k in range(int(lo // 100) + 1, int(hi // 100) + 1):          # 100 ms map releases (map_hz 10)
            ax.axvline(k * 100 - lo, color="#616161", ls=":", lw=0.6)
        if t_end < hi: ax.axvline(t_end - lo, color="#D55E00", lw=1.5)
        ax.set_yticks(range(16)); ax.set_yticklabels(rows, fontsize=9); ax.set_ylim(15.6, -0.6)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        bx = busy(B, range(8))
        ax.set_title(f"{name}    busy (board work): X100 {bx:.0f}%, A100 {busy(B, range(8, 16)):.0f}%" +
                     ("  (over 100%: the plans need more than the X100 cluster has at 50 Hz)" if bx > 100 else ""), loc="left", fontsize=12)
    axs[1].set_xlim(0, hi - lo)
    step = 250 if a.win >= 1.5 else 50 if a.win >= 0.25 else 20
    tk = list(range(0, int(hi - lo) + 1, step))
    axs[1].set_xticks(tk); axs[1].set_xticklabels([f"{(lo + t) / 1e3:.2f}" for t in tk])
    end = f"; solid line: episode end ({'fell' if e['fell'] else 'success' if e['success'] else 'time cap'} at {e['t']:.2f} s, x {e['x']:.2f} m)" if t_end < hi else ""
    axs[1].set_xlabel(f"sim time (s)  =  K3 virtual time; dotted: 100 ms map releases{end}")
    miss = (f"deadline misses over the whole run: gmpc MPC {miss_mpc}/{nplan} (plan > 20 ms; board plan_ms median {med:.1f}, p99 {p99:.1f}),"
            f" elevation map {miss_map}/{len(maps_tr)} (> 100 ms), student - (modelled)")
    fig.suptitle(f"{a.title}, {e.get('arb')} level {e.get('level')}, {a.t0:.1f}-{a.t0 + a.win:.1f} s\n{miss}", x=0.01, ha="left", fontsize=13)
    axs[0].legend(handles=[Patch(facecolor="white", edgecolor=COL["stu"], hatch="////", label=LAB["stu"])] +
                  [Patch(color=COL[k], label=LAB[k]) for k in ("mpc", "over", "map")],
                  loc="lower left", bbox_to_anchor=(0, 1.08), ncol=4, frameon=False, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
