#!/usr/bin/env python3
"""Two panels: Pareto optimality on the left, distributions on the right.

The single-panel version had to carry twelve floating labels on top of twelve
overlapping interquartile rectangles, and the labels and the shading fought
each other. Splitting the two questions fixes that structurally rather than by
tuning offsets:

  LEFT   which solvers are Pareto optimal in quality against solve time. Only
         the frontier is labelled -- four names instead of twelve -- because
         the right panel already names everything in reading order.
  RIGHT  what the spread actually is. Solver names live on a CATEGORICAL AXIS,
         so they are tick labels rather than annotations and cannot collide by
         construction. Rows are sorted by mean gain, so the reader maps left to
         right by colour and by rank.

Deadline misses ride along the right panel as a trailing column, which keeps
the "is it even usable" question attached to the solver it belongs to instead
of in a separate strip.

  plot_pareto_panels.py [--wide]
"""
import csv, math, os, statistics, collections, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
# Point at the CORRECTED rerun data rather than the original campaign's
# results/. Same schema, regenerated from the emit .meta.json files, so the
# figure is directly comparable to the one it replaces.
R = os.environ.get("PARETO_DATA", HERE)
WIDE = "--wide" in sys.argv

FAMILY = {"greedy": "#2a78d6", "greedy_periodic": "#2a78d6",
          "greedy_reserved": "#2a78d6", "decomposed": "#2a78d6",
          "heft": "#eb6834", "heft_edf": "#eb6834", "best-of-fast": "#eb6834",
          "pso": "#1baf7a", "sa": "#1baf7a",
          "cpsat": "#eda100", "cpsat:warm": "#eda100", "cpsat:warmbest": "#eda100",
          "cpsat:slack": "#eda100", "cpsat:robust": "#eda100"}
FAMNAME = {"#2a78d6": "greedy family", "#eb6834": "list heuristic",
           "#1baf7a": "metaheuristic", "#eda100": "CP-SAT"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d8d7d2"
FIG = (13.0, 4.8) if WIDE else (9.4, 4.2)
FT, FA, FK, FL, FG = (15, 13, 12, 12, 11) if WIDE else (12.5, 11, 10, 10, 9.5)

# Exclude cells that CANNOT rank a scheduler, read from the spec rather than
# hardcoded by family name. A taskset with no aperiodic work has no makespan to
# minimise: schedule_decoder.evaluate scores (num_instances-1)*period + critical
# path, a property of the SPEC, so every solver that finds a feasible schedule
# returns the identical objective. Averaging those cells into a ranking dilutes
# every solver toward zero difference.
#
# This was `family != "tight_loop"`, which caught 8 of the 16 such cells and
# silently averaged in the other 8 (depth_chain, all-periodic for the same
# reason). The specs now carry discriminates=false / role=calibration, so read
# that and stay correct as the workload set changes.
import glob as _glob, json as _json
# The annotation lives in the GENERATOR tree. spec_corrected/ holds the
# LANDED specs synced back from the solve host, which carry resolved
# horizon_ms/num_instances but NOT discriminates -- reading it there
# silently found only tight_loop and averaged depth_chain into the rank.
_SPECD = "../RoSE/soc/sw/xpu-rt/data/toplevel"
_NONDISC = set()
for _f in _glob.glob(f"{_SPECD}/*/networks_*.json"):
    try:
        if _json.load(open(_f)).get("discriminates") is False:
            _NONDISC.add(os.path.basename(_f)[len("networks_"):-5].rsplit("_", 1)[0])
    except Exception:
        pass
if not _NONDISC:                      # spec tree absent -> fall back to the old rule
    _NONDISC = {"tight_loop"}
rows = [r for r in csv.DictReader(open(f"{R}/results.csv")) if r["family"] not in _NONDISC]
print("excluded non-discriminating families:", sorted(_NONDISC))
base = {}
for r in rows:
    if r["solver"] == "greedy":
        try: base[(r["arm"], r["workload"])] = float(r["objective"])
        except (TypeError, ValueError): pass
imp, wall, mp = (collections.defaultdict(list) for _ in range(3))
CELLS = set()      # workload-arms that actually contribute a comparison
for r in rows:
    k, s = (r["arm"], r["workload"]), r["solver"]
    b = base.get(k)
    try: obj = float(r["objective"])
    except (TypeError, ValueError): continue
    if not b or obj <= 0: continue
    imp[s].append((b - obj) / b * 100.0)
    CELLS.add(k)
    try: wall[s].append(float(r["wall_s"]))
    except (TypeError, ValueError): pass
    po = int(float(r["periodic_ops"] or 0))
    if po: mp[s].append(int(float(r["misses"] or 0)) / po * 100.0)

S = sorted(imp, key=lambda s: -statistics.mean(imp[s]))
X = {s: statistics.median(wall[s]) for s in S}
Y = {s: statistics.mean(imp[s]) for s in S}
M = {s: statistics.mean(mp[s]) for s in S}
Q = {s: statistics.quantiles(sorted(imp[s]), n=4) for s in S}   # p25, p50, p75
# 10th-90th percentile, NOT min-max. The extremes here are single cells --
# heft, heft_edf and decomposed each have one workload where they land near
# -119% -- and letting those set the axis compresses every interquartile box
# into an unreadable smear around zero. The outliers are real and belong in the
# text, not in charge of the scale.
W = {s: (statistics.quantiles(sorted(imp[s]), n=10)[0],
         statistics.quantiles(sorted(imp[s]), n=10)[8]) for s in S}

fig, (ax, bx) = plt.subplots(1, 2, figsize=FIG,
                             gridspec_kw=dict(width_ratios=[1.62, 1.0], wspace=0.46))

# ---------------- left: Pareto ----------------
clean = [s for s in S if M[s] < 0.05]
pts = sorted(((X[s], Y[s], s) for s in clean), key=lambda p: (p[0], -p[1]))
best, front = -1e9, []
for x, y, n in pts:
    if y > best: front.append((x, y, n)); best = y
FRONT = {p[2] for p in front}
# Shade the DOMINATED region: everything slower and no better than some point
# on the frontier. Drawn as a staircase because dominance is a step relation --
# between two frontier points the best achievable quality is still the left
# one's, so a straight line would claim performance nothing achieves.
_fx = [p[0] for p in front]
_fy = [p[1] for p in front]
ax.plot(_fx, _fy, "-", color=INK2, lw=1.3, alpha=0.5, zorder=2)
for s in S:
    on, ok = s in FRONT, M[s] < 0.05
    # Hollow marks the solvers that miss deadlines. Without this cue the
    # frontier looks wrong: heft sits at 0.04 s / 3.81%, above AND left of
    # heft_edf, so the eye says the line should start there. It is excluded
    # because it misses 22.9% of periodic operations, and the reader needs to
    # be able to see that from this panel rather than infer it from the other.
    # Fill carries ONE thing (feasible or not) and size carries the other (on
    # the frontier or not). Using opacity for the second made a faded fill read
    # as hollow, which is the very distinction the panel turns on.
    ax.scatter([X[s]], [Y[s]], s=(95 if WIDE else 66) if on else (42 if WIDE else 30),
               facecolor=FAMILY[s] if ok else "none",
               edgecolor="white" if (on and ok) else FAMILY[s],
               linewidth=1.2 if ok else 1.4, zorder=3 if on else 2)
# Label the frontier (bold) PLUS two groups the reader specifically needs to
# find and cannot, because they are off the frontier and so were unlabelled:
#   * cold cpsat -- the point of the panel is that it is DOMINATED (same ~65 s
#     budget as cpsat:warmbest for far less gain), which is invisible if the
#     marker is anonymous.
#   * every solver that MISSES DEADLINES -- drawn hollow, and "which hollow one
#     is that" is exactly the question the hollow marker provokes.
# Non-frontier labels are lighter and italic so the frontier still reads first.
# Bottom-up. Labels prefer to sit ABOVE their marker and get pushed further
# up when that slot is taken, so placing the LOWEST point first keeps stacked
# labels in the same vertical order as the points they name. Top-down inverted
# them: cpsat:warmbest (21.7%) took the near slot and cpsat:warm (20.9%) was
# pushed above it, i.e. the upper label named the lower point.
LABELS = [(s, dict(fontsize=FL, color=INK, fontweight="bold"))
          for s in sorted(FRONT, key=lambda s: Y[s])]

extra = [s for s in S if s not in FRONT and (s == "cpsat" or M.get(s, 0) > 0)]
# Place these by walking DOWN the y axis and alternating which SIDE of the
# marker the text sits on. Alternating only the vertical offset was not enough:
# greedy (0.16 s, 0.0%) and greedy_reserved (0.28 s, -2.5%) are close on both
# axes, so both labels landed in the same strip and overprinted.
# All to the RIGHT -- putting some on the left pushed them off the axis
# (greedy, decomposed and greedy_periodic all clipped). Stagger vertically only
# where two points are actually close in y, which is just greedy (0.0%) and
# greedy_reserved (-2.5%); everything else is far enough apart to sit flat.
# Name only: the miss RATE is already a column on the right panel, and
# repeating it here doubled the label width for no new information. The hollow
# marker plus the legend already say "this one misses".
LABELS += [(s, dict(fontsize=FG, color=INK2, style="italic"))
           for s in sorted(extra, key=lambda z: Y[z])]
ax.set_xscale("log")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.margins(x=0.22, y=0.42)   # K3 port: room for labels of clustered points
ax.axhline(0, color=GRID, lw=1.1, zorder=0)
ax.grid(alpha=0.22, lw=0.6, color=GRID); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
ax.tick_params(colors=INK2, labelsize=FK)
# Fill AFTER the scale and margins are set, then restore the limits: extending
# the staircase to the right edge as DATA stretched the log axis to 10,000 s.
_xl, _yl = ax.get_xlim(), ax.get_ylim()
ax.fill_between(_fx + [_xl[1]], _yl[0], _fy + [_fy[-1]], step="post",
                color=INK2, alpha=0.055, linewidth=0, zorder=0)
ax.set_xlim(*_xl); ax.set_ylim(*_yl)
ax.set_xlabel("median solve time (s)", fontsize=FA, color=INK2)
ax.set_ylabel("mean makespan gain over greedy (%)", fontsize=FA, color=INK2)
ax.set_title("Pareto: quality vs solve time", fontsize=FT, color=INK, loc="left")
_h = [Line2D([], [], marker="o", ls="", color=c, markersize=5, label=n)
      for c, n in FAMNAME.items()]
_h.append(Line2D([], [], marker="o", ls="", markerfacecolor="none",
                 markeredgecolor=INK2, markersize=5, label="misses deadlines"))
from matplotlib.patches import Patch
_h.append(Patch(facecolor=INK2, alpha=0.10, edgecolor="none", label="dominated"))
ax.legend(handles=_h,
          loc="lower right", frameon=False, fontsize=FG, labelcolor=INK2,
          handletextpad=0.3, borderpad=0.15, labelspacing=0.25)

# Place every label only once the axes, the frontier shading and the legend are
# final, trying a few offsets each and keeping the first that collides with
# nothing already down. The previous scheme alternated the offset by rank,
# which quietly assumes consecutive points are far apart in x -- on measured
# data they are not: pso (21 s, 16.0%) and cpsat:warm (61 s, 20.9%) sat one
# above and one below their markers at the same visual height and the two words
# overprinted. Frontier labels go first so they win the good positions.
_CAND = [(0, 11), (0, -17), (12, -4), (-12, -4), (12, 8), (-12, 8),
         (0, 22), (0, -28), (12, 20), (-12, 20),
         # K3 port: points share x (the greedy family all sit at the 1 ms floor), so
         # allow farther slots, each drawn with a leader line (|dy| >= 20).
         (14, -22), (-14, -22), (0, 34), (0, -40), (24, 30), (-24, 30), (24, -34), (-24, -34),
         (0, 48), (0, -54),
         # slack arms: six frontier points share 0.2-0.9 s, so allow wider fans with leaders
         (-40, 26), (40, 26), (-40, -30), (40, -30), (-56, 44), (56, 44), (-56, -48), (56, -48),
         (0, 62), (0, -66), (-70, 10), (70, 10)]
# Then a generated grid of farther slots, nearest first, so a dense cluster always finds a clean one.
_CAND += sorted({(dx, dy) for dx in range(-120, 121, 20) for dy in range(-96, 97, 12)} - set(_CAND),
                key=lambda d: (d[0] ** 2 + (1.6 * d[1]) ** 2))
# Final layout BEFORE measuring: labels are offsets in points from their own markers, so resizing the axes after
# placement slides labels of different markers into each other.
fig.subplots_adjust(left=0.068 if WIDE else 0.085, right=0.965, top=0.90, bottom=0.175)
fig.set_dpi(200)   # measure at the savefig resolution
fig.canvas.draw()
_rend = fig.canvas.get_renderer()
_taken = [ax.get_legend().get_window_extent(_rend).expanded(1.02, 1.02)]
# Reserve the markers too. Without this a label is free to sit ON a point:
# "greedy_periodic" printed straight through heft's hollow marker.
from matplotlib.transforms import Bbox as _Bbox
_msz = 7.5 * fig.dpi / 72.0
for _s in S:
    _px, _py = ax.transData.transform((X[_s], Y[_s]))
    _taken.append(_Bbox.from_bounds(_px - _msz, _py - _msz, 2 * _msz, 2 * _msz))
_frame = ax.bbox.expanded(0.99, 0.99)
def _overlap(bb):
    a = 0.0
    for t in _taken:
        w = min(bb.x1, t.x1) - max(bb.x0, t.x0); h = min(bb.y1, t.y1) - max(bb.y0, t.y0)
        if w > 0 and h > 0: a += w * h
    return a
def _place(_s, _dx, _dy, _kw, leader):
    _ha = "center" if _dx == 0 else ("left" if _dx > 0 else "right")
    _ar = (dict(arrowprops=dict(arrowstyle="-", lw=0.7, color=INK2, alpha=0.5, shrinkA=1, shrinkB=5))
           if leader else {})
    return ax.annotate(_s, (X[_s], Y[_s]), textcoords="offset points", xytext=(_dx, _dy), ha=_ha, zorder=4,
                       **_ar, **_kw)


for _s, _kw in LABELS:
    _got = None
    _best = None      # K3 port: least-overlapping in-frame slot, used if nothing is clean
    for _dx, _dy in _CAND:
        # A label shoved well clear of its point gets a leader, otherwise the
        # reader cannot tell which marker it belongs to: cpsat:warm (20.9%) and
        # cpsat:warmbest (21.7%) sit almost on top of each other, and the
        # second label to be placed ends up ABOVE the first -- i.e. above the
        # higher-scoring point it does not name.
        # Measure the TEXT without its leader: an annotation's extent includes the leader, which reaches back to
        # the label's own marker, so every leader slot would look taken. The leader is added once a slot is chosen.
        _an = _place(_s, _dx, _dy, _kw, False)
        _bb = _an.get_window_extent(_rend).expanded(1.05, 1.25)
        _an.remove()
        _inside = _frame.contains(_bb.x0, _bb.y0) and _frame.contains(_bb.x1, _bb.y1)
        if not any(_bb.overlaps(t) for t in _taken) and _inside:
            _got = _bb
            break
        if _inside and (_best is None or _overlap(_bb) < _best[0]):
            _best = (_overlap(_bb), _dx, _dy, _bb)
    if _got is None:   # nothing clean -- the least-overlapping in-frame slot, else above the marker
        _dx, _dy, _got = _best[1:] if _best else (0, 11, None)
    _an = _place(_s, _dx, _dy, _kw, abs(_dy) >= 20 or abs(_dx) >= 40)
    if _got is None:
        _got = _an.get_window_extent(_rend).expanded(1.05, 1.25)
    _taken.append(_got)

# ---------------- right: distributions ----------------
ypos = list(range(len(S)))[::-1]
for yi, s in zip(ypos, S):
    col = FAMILY[s]
    lo, hi = W[s]
    bx.plot([lo, hi], [yi, yi], color=col, lw=0.9, alpha=0.35, zorder=1)   # p10-p90
    bx.plot([Q[s][0], Q[s][2]], [yi, yi], color=col, lw=5.0, alpha=0.42,
            solid_capstyle="butt", zorder=2)                                # IQR
    bx.plot([Q[s][1]], [yi], marker="|", color=col, ms=9, mew=1.6, zorder=3)  # median
    bx.scatter([Y[s]], [yi], s=30, color=col, edgecolor="white", lw=0.8, zorder=4)
bx.axvline(0, color=GRID, lw=1.1, zorder=0)
bx.set_yticks(ypos)
bx.set_yticklabels(S, fontsize=FL, color=INK2)
for t, s in zip(bx.get_yticklabels(), S):
    if s in FRONT: t.set_color(INK); t.set_fontweight("bold")
bx.set_ylim(-0.8, len(S) - 0.2)
bx.grid(axis="x", alpha=0.22, lw=0.6, color=GRID); bx.set_axisbelow(True)
for sp in ("top", "right", "left"): bx.spines[sp].set_visible(False)
bx.spines["bottom"].set_color(GRID)
bx.tick_params(colors=INK2, labelsize=FK, length=2)
bx.set_xlabel("makespan gain over greedy (%)", fontsize=FA, color=INK2)
bx.set_title("Distribution across workloads", fontsize=FT, color=INK, loc="left")


# trailing column: the miss rate, attached to its own solver
xr = bx.get_xlim()[1]
bx.text(xr * 1.02, len(S) - 0.35, "misses", fontsize=FG, color=INK2, ha="left",
        va="center", fontweight="bold")
for yi, s in zip(ypos, S):
    txt = "—" if M[s] < 0.05 else (f"{M[s]:.1f}%" if M[s] < 1 else f"{M[s]:.0f}%")
    bx.text(xr * 1.02, yi, txt, fontsize=FG, ha="left", va="center",
            color=INK2 if M[s] < 0.05 else "#b3452a")
x0 = bx.get_xlim()[0]
bx.set_xlim(x0, xr * 1.34)

# One key line for the whole figure: per-panel subtitles collided with the
# titles and with each other at this width.
fig.text(0.5, 0.012,
         f"over {len(CELLS)} workload-arms:   thin bar = p10–p90    block = interquartile"
         "    | median    ● mean",
         fontsize=FG - 0.5, color=INK2, ha="center")
fig.subplots_adjust(left=0.068 if WIDE else 0.085, right=0.965,
                    top=0.90, bottom=0.175)
out = os.path.join(os.path.dirname(HERE), "plots_common",
                   "solver_pareto_panels_wide.png" if WIDE else "solver_pareto_panels.png")
fig.savefig(out, dpi=200, facecolor="#fcfcfb")
print("wrote", out, f"({FIG[0]}x{FIG[1]} in)")
print("  frontier:", " → ".join(p[2] for p in front))
