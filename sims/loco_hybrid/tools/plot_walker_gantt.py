"""plot_walker_gantt.py: the K3 walker's loco-hybrid mode tables as scheduled vs as executed (k3-rocky), in the layout of
sims/forest_dog/board_k3/plot_k3_gantt.py.

  top     the MMTABLEs as scheduled: each epoch g runs the table of its latched mode (MODEEP lines of the run's log),
          every entry at the epoch's base + its table start, for its table duration, on its CPU set
  bottom  executed: the walker's per-entry records (OUTPREFIX.<table>.csv of a table / mode run, wall clock), or with
          --trace the K3MMTRACE lines of a --serve-periodic session (virtual clock = sim time)
Misses (whole run): response = end - release (release = epoch base + table start) > the node's period; MPC releases the
walker dropped (--shed, status 2) are counted apart. Mode bands above each panel.

usage: plot_walker_gantt.py --tables T0,T1,.. --log RUN.log --csv OUTPREFIX --out OUT.png [--t0 S] [--win S] [--title T]
       plot_walker_gantt.py --tables .. --trace SESSION.log --out OUT.png ...   (serve-periodic session)"""
import argparse, csv, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

COL = {"stu": "#CC79A7", "mpc": "#0072B2", "map": "#009E73", "over": "#D55E00"}
LAB = {"stu": "student (stairs 1b fp16 transformer, 2 steps)", "mpc": "gmpc sampling MPC (8-thread team)",
       "map": "elevation map (emap, 1 thread)", "over": "MPC past its 20 ms period"}
RAIN = ["#e6194b", "#f58231", "#ffe119", "#3cb44b", "#42d4f4", "#4363d8", "#911eb4"]   # red .. violet
MODEC = ["#f0f0f0", "#d9d9d9", "#fde0b6", "#c6dbef", "#9ecae1"]
MODEN = ["M0_blind", "M0_look", "M1_watch", "M2_mpc_lo", "M3_mpc_hi"]


def read_table(p):
    tok = [t for l in open(p) if not l.startswith("#") for t in l.split()]
    i = 0
    def nx():
        nonlocal i; i += 1; return tok[i - 1]
    assert nx() == "MMTABLE"; nx()
    nx(); H = float(nx()); nx(); nx(); nx(); nx(); nx(); nx()
    nx(); nn = int(nx()); nodes = []
    for _ in range(nn):
        nx(); name = nx(); nx(); P = float(nx()); nx(); nodes.append((name, P))
    nx(); nx(); nx(); ne = int(nx()); ents = []
    for _ in range(ne):
        nx(); eid = int(nx()); nd = int(nx()); inst = int(nx()); nx(); nx(); nx(); nx()
        st = float(nx()); dur = float(nx()); nx(); nx(); nx(); nx(); nc = int(nx())
        cpus = [int(nx()) for _ in range(nc)]; npd = int(nx())
        for _ in range(npd): nx(); nx()
        ents.append(dict(node=nodes[nd][0], P=nodes[nd][1], start=st, dur=dur, cpus=cpus))
    return dict(H=H, ents=ents, mode=int(re.search(r"m(\d)_", os.path.basename(p)).group(1)) if re.search(r"m(\d)_", os.path.basename(p)) else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", required=True); ap.add_argument("--log", default=None); ap.add_argument("--csv", default=None)
    ap.add_argument("--trace", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--tick-ms", type=float, default=0.0, help="vertical line every TICK ms (e.g. 20: the walker's windows)")
    ap.add_argument("--rainbow", action="store_true", help="each MPC plan in the colour of the tick it was released in "
                    "(rainbow cycle), same colour scheduled and executed; the part past its period hatched; tick number on the bar")
    ap.add_argument("--stu-label", default=None, help="legend text of the student (default: the stairs 1b load)")
    ap.add_argument("--t0", type=float, default=0.0); ap.add_argument("--win", type=float, default=3.0)
    ap.add_argument("--title", default="XPU-RT walker mode tables on the K3, loco-hybrid (student + map + MPC)")
    a = ap.parse_args()
    if a.rainbow: COL["stu"], COL["map"] = "#9a9a9a", "#5a4632"     # neutral, off the rainbow
    if a.stu_label: LAB["stu"] = a.stu_label
    tabs = [read_table(p) for p in a.tables.split(",")]
    # epochs: (table index, base ms)
    eps, t0ns = [], None
    if a.trace:                                         # serve session: MODEEP bases are virtual (t0 = 0)
        a.log = a.trace; t0ns = 0
    if a.log and any(l.startswith("MODEEP") for l in open(a.log)):
        for l in open(a.log):
            m = re.match(r"MODEEP (\d+) mode=(\d+) base_ns=(\d+)", l)
            if m: eps.append((int(m.group(2)), int(m.group(3))))
            m = re.match(r"RESULT modes .* t0_ns=(\d+)", l)
            if m and not a.trace: t0ns = int(m.group(1))
        eps = [(t, (b - t0ns) / 1e6) for t, b in eps]
    recs = []                                           # (table, epoch, entry, st_ms, en_ms, status)
    if a.trace:
        for l in open(a.trace):
            m = re.match(r"K3MMTRACE win=\d+ ep=(\d+) node=\S+ group=\S+ st_ms=([\d.]+) en_ms=([\d.]+) cpus=\S+ tab=(\d+) entry=(\d+) status=(\d+)", l)
            if m: recs.append((int(m.group(4)), int(m.group(1)), int(m.group(5)), float(m.group(2)), float(m.group(3)), int(m.group(6))))
        if not eps:                                     # no MODEEP (a board session's stdout tail is lost when it closes):
            tab_of = {}                                 # epochs are contiguous (--mode-latch-us 0), each has a student entry
            for t, g, *_ in recs: tab_of[g] = t
            b = 0.0
            for g in range(max(tab_of) + 1):
                t = tab_of.get(g, eps[-1][0] if eps else 0); eps.append((t, b)); b += tabs[t]["H"]
        last = max(r[4] for r in recs if r[5] == 0)        # drop the epochs latched after the session's end
        eps = [e for e in eps if e[1] <= last + 1]
        recs = [r for r in recs if r[1] < len(eps)]
    if a.csv:
        for t in range(len(tabs)):
            p = f"{a.csv}.{t}.csv"
            if not os.path.exists(p): continue
            for x in csv.DictReader(open(p)):
                z = t0ns if t0ns is not None else int(x["t0_ns"])
                recs.append((t, int(x["epoch"]), int(x["entry"]), (int(x["start_ns"]) - z) / 1e6, (int(x["end_ns"]) - z) / 1e6, int(x["status"])))
        if not eps:                                     # one table: epoch g at g H
            T = tabs[0]; ne = 1 + max(r[1] for r in recs)
            eps = [(0, g * T["H"]) for g in range(ne)]
    lo, hi = a.t0 * 1e3, (a.t0 + a.win) * 1e3
    # scheduled bars and per-record release
    sched = []
    for g, (t, b) in enumerate(eps):
        for e in tabs[t]["ents"]:
            sched.append((e["node"], b + e["start"], b + e["start"] + e["dur"], e["cpus"], b + e["start"] + e["P"], b + e["start"]))
    exe, miss, nrel, shed, resp = [], {}, {}, {}, {}
    for t, g, ei, st, en, status in recs:
        e = tabs[t]["ents"][ei]; rel = eps[g][1] + e["start"]; n = e["node"]
        nrel[n] = nrel.get(n, 0) + 1
        if status == 2: shed[n] = shed.get(n, 0) + 1; continue
        if status: continue
        r_ = en - rel; resp.setdefault(n, []).append(r_)
        if r_ > e["P"] + 1e-6: miss[n] = miss.get(n, 0) + 1
        exe.append((n, st, en, e["cpus"], rel + e["P"], rel))
    rows = [f"X100 #{i}" for i in range(8)] + [f"A100 #{i}" for i in range(8, 16)]
    fig, axs = plt.subplots(2, 1, figsize=(16, 11), sharex=True)

    def busy(B, cpus):
        s = sum((min(en, hi) - max(b, lo)) * len([c for c in cc if c in cpus]) for _, b, en, cc, *_ in B if en > lo and b < hi)
        return 100 * s / ((hi - lo) * len(cpus))
    for ax, B, name in ((axs[0], sched, "Scheduled (walker mode tables)"), (axs[1], exe, "Executed on the K3 (walker records)")):
        for k, b, en, cc, *dl in B:
            if en < lo or b > hi: continue
            if a.rainbow and k == "mpc":
                kt = int(round(dl[1] / 20.0)); col = RAIN[kt % len(RAIN)]; P_ = dl[0]
                for c in cc:
                    ax.barh(c, min(en, P_) - b, left=b - lo, height=0.84, color=col, edgecolor="black", linewidth=0.4)
                    if en > P_:                       # on top: in the schedule the next tick's plan overlaps it
                        ax.barh(c + 0.21, en - P_, left=P_ - lo, height=0.42, color=col, edgecolor="black", linewidth=0.4,
                                hatch="////", zorder=3)
                ax.text(b - lo + 0.5, cc[0], f"k{kt}", fontsize=7.5, va="center", clip_on=True, zorder=4)
                continue
            for c in cc:
                if k == "mpc" and dl and en > dl[0] and not a.rainbow:
                    ax.barh(c, dl[0] - b, left=b - lo, height=0.84, color=COL[k], edgecolor="white", linewidth=0.3)
                    ax.barh(c, en - dl[0], left=dl[0] - lo, height=0.42, color=COL["over"], edgecolor="white", linewidth=0.3, zorder=3)
                else:
                    ax.barh(c, en - b, left=b - lo, height=0.84, color=COL[k], edgecolor="white", linewidth=0.3)
        for g, (t, b) in enumerate(eps):              # mode band
            e_ = eps[g + 1][1] if g + 1 < len(eps) else b + tabs[t]["H"]
            if e_ < lo or b > hi: continue
            ax.barh(-1.1, e_ - b, left=b - lo, height=0.7, color=MODEC[tabs[t]["mode"] % 5], edgecolor="none")
            if g == 0 or eps[g - 1][0] != t:
                ax.text(max(b, lo) - lo + 1, -1.1, MODEN[tabs[t]["mode"]], va="center", fontsize=8.5)
        ax.axhline(7.5, color="#9e9e9e", lw=1.0)
        if a.tick_ms > 0:
            t_ = (int(lo // a.tick_ms)) * a.tick_ms
            while t_ <= hi:
                if t_ >= lo: ax.axvline(t_ - lo, color="#444444", lw=0.8, ls="--", zorder=0.5)
                t_ += a.tick_ms
        ax.set_yticks(range(-1, 16)); ax.set_yticklabels(["mode"] + rows, fontsize=9); ax.set_ylim(15.6, -1.7)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.set_title(f"{name}    busy: X100 {busy(B, range(8)):.0f}%, A100 {busy(B, range(8, 16)):.0f}%", loc="left", fontsize=12)
    axs[1].set_xlim(0, hi - lo)
    step = a.tick_ms if a.tick_ms > 0 and (hi - lo) / a.tick_ms <= 30 else 250 if a.win >= 1.5 else 50 if a.win >= 0.25 else 20
    tk = [step * i for i in range(int((hi - lo) / step) + 1)]
    axs[1].set_xticks(tk); axs[1].set_xticklabels([f"{(lo + t) / 1e3:.2f}" for t in tk])
    axs[1].set_xlabel("time (s) from the run's t0" + ("  =  K3 virtual time (sim time)" if a.trace else ""))
    med = lambda v: sorted(v)[len(v) // 2] if v else 0
    ms = ", ".join(f"{n} {miss.get(n, 0)}/{nrel[n]}" + (f" (+{shed[n]} dropped)" if shed.get(n) else "") +
                   f" [resp p50 {med(resp.get(n, [])):.1f} ms]" for n in ("stu", "map", "mpc") if n in nrel)
    fig.suptitle(f"{a.title}, {a.t0:.1f}-{a.t0 + a.win:.1f} s\ndeadline misses over the whole run (response > period): {ms}", x=0.01, ha="left", fontsize=13)
    hs = [Patch(color=COL[k], label=LAB[k]) for k in ("stu", "map", "mpc", "over")]
    if a.rainbow:
        hs = [Patch(color=COL[k], label=LAB[k]) for k in ("stu", "map")] + \
             [Patch(facecolor=RAIN[0], edgecolor="black", label="MPC plan released at tick k (colour cycles per tick, label k)"),
              Patch(facecolor=RAIN[0], edgecolor="black", hatch="////", label="MPC past its 20 ms period")]
    axs[0].legend(handles=hs,
                  loc="lower left", bbox_to_anchor=(0, 1.06), ncol=4, frameon=False, fontsize=10.5)
    fig.tight_layout(); fig.savefig(a.out, dpi=120); print("wrote", a.out, "|", ms)


if __name__ == "__main__":
    main()
