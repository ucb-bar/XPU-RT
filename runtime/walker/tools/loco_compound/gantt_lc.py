#!/usr/bin/env python3
"""loco-compound phase 2: real-time Gantt of one board run (style of vq-rt-gantt gantt.py): rows A78C 0-3, A55 4-5, GPU, NPU;
colour = task; mode switches dashed; deadline misses marked; one 100 ms inset per phase (E, V, X, X+C parser, X after).
  gantt_lc.py RUNDIR TAG TITLE OUT_PREFIX   (reads RUNDIR/TAG_records.json, RUNDIR/TAG_metrics.json from analyze_run.py)"""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

RUN, TAG, TITLE, OUT = sys.argv[1:5]
R = json.load(open(f"{RUN}/{TAG}_records.json"))
M = json.load(open(f"{RUN}/{TAG}_metrics.json"))
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CAT = [("policy", "DiffuseLoco dg5 ft3 student (NPU)"), ("depth", "Depth Anything V2 252x448"), ("seg", "CLIPSeg (@352 R0; @160 R2)"),
       ("vipl", "ViPlanner"), ("sup", "support net, DINOv2-S"), ("mpc", "MPC v4m3 (split: A78C + GPU; hatched: GPU form)"),
       ("lang", "command: Whisper ASR (A78C), Qwen parser (NPU), grounding (hatched)"), ("svc", "elevation map / Silero VAD")]
COL = {k: PAL[i] for i, (k, _) in enumerate(CAT)}
CATOF = {"stu": "policy", "da2": "depth", "da2m": "depth", "da2s": "depth", "clips": "seg", "clip": "seg", "vipl": "vipl", "sup": "sup", "mpc": "mpc",
         "asr": "lang", "q": "lang", "qh": "lang", "gnd": "lang", "map": "svc", "vad": "svc"}
ROWS = ["A78C 0", "A78C 1", "A78C 2", "A78C 3", "A55 4", "A55 5", "GPU", "NPU"]
Y = {r: len(ROWS) - 1 - i for i, r in enumerate(ROWS)}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"


def rows_of(r):
    c = r["cpus"]
    if 16 in c:
        return ["NPU"]
    if 18 in c:
        return ["GPU"]
    rs = [f"A78C {x}" if x < 4 else f"A55 {x}" for x in c]
    return rs + (["GPU"] if r["model"].endswith("@S") else [])


def hatch(r):
    return "////" if r["node"] == "gnd" or (r["node"] == "mpc" and r["model"].endswith("@G")) else None


def draw(ax, a, b, scale, lw_min=0.0):
    import collections
    bars = collections.defaultdict(list)          # one broken_barh call per (row, colour, hatch)
    for r in R:
        if r["status"] == 2 or r["e"] < a or r["s"] > b:
            continue
        for row in rows_of(r):
            if row not in Y:
                continue
            x0 = (max(r["s"], a) - a) * scale
            w = max((min(r["e"], b) - max(r["s"], a)) * scale, lw_min)
            bars[(row, CATOF[r["node"]], hatch(r))].append((x0, w))
    for (row, cat, ht), xs in bars.items():
        ax.broken_barh(xs, (Y[row] - 0.36, 0.72), facecolors=COL[cat], edgecolors="none", hatch=ht, linewidth=0)
    for r in R:
        if r["miss"] and a <= r["e"] <= b:
            ax.plot([(r["e"] - a) * scale], [Y[rows_of(r)[0]] + 0.5], marker="v", ms=4, color=INK, mec="white", mew=0.4, zorder=5)
        if r["status"] == 2 and a <= r["s"] <= b:
            ax.plot([(r["s"] - a) * scale], [Y[rows_of(r)[0]] + 0.5], marker="x", ms=5, color="#e34948", zorder=5)
    for g, tab, t in M["switches"]:
        if a < t < b:
            ax.axvline((t - a) * scale, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
    ax.set_yticks([Y[r] for r in ROWS]); ax.set_yticklabels(ROWS, fontsize=7, color=MUTED)
    ax.set_ylim(-0.6, len(ROWS) - 0.4)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(axis="x", colors=MUTED, labelsize=7); ax.tick_params(axis="y", length=0)
    for y in (Y["A55 5"] - 0.5, Y["A78C 3"] - 0.5):
        ax.axhline(y, color=GRID, lw=0.6)


PH = M["phases"]
END = PH[-1]["t1"]
fig = plt.figure(figsize=(15, 8.2))
gs = fig.add_gridspec(2, 5, height_ratios=[1.3, 1.0], hspace=0.42, wspace=0.28)
ax = fig.add_subplot(gs[0, :])
draw(ax, 0.0, END, 1.0)
for p in PH:
    if p["mode"].startswith("X+C"):
        ax.axvspan(p["t0"], p["t1"], color="#f3f2ee", zorder=0)
    ax.text((p["t0"] + p["t1"]) / 2, len(ROWS) - 0.2, p["phase"], ha="center", va="bottom", fontsize=8, color=INK)
ax.set_xlim(0, END); ax.set_xlabel("time on the VENTUNO Q (s); a-e: the 100 ms windows below", fontsize=8, color=MUTED, labelpad=16)
cmd = M["command"]
eou = cmd.get("eou_detect_s", 12.0)
xp = [p for p in PH if p["mode"] == "X"]
INS = [("E", 1.5), ("V", 5.0), ("X", round(xp[0]["t0"] + 1.5, 1) if xp else 10.0),
       ("X+C (ASR)", round(eou + 0.4, 1)), ("X+C (parser)", round(eou + 1.5, 1))]
for i, (lab, a) in enumerate(INS):
    b = a + 0.1
    ax.annotate("abcde"[i], xy=((a + b) / 2, -0.55), xytext=((a + b) / 2, -1.6), ha="center", fontsize=8, fontweight="bold",
                color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.6), annotation_clip=False)
    axi = fig.add_subplot(gs[1, i])
    draw(axi, a, b, 1e3, lw_min=0.05)
    axi.set_xlim(0, 100); axi.set_xticks([0, 25, 50, 75, 100])
    axi.set_title(f"{'abcde'[i]}  {lab}: {a:.1f}-{b:.1f} s", loc="left", fontsize=8, color=INK)
    axi.set_xlabel("ms in the window", fontsize=7, color=MUTED)
    if i:
        axi.set_yticklabels([])
h = [Patch(facecolor=COL[k], label=l) for k, l in CAT]
h += [Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="mode switch (table latched)"),
      Line2D([], [], color=INK, marker="v", ls="none", ms=5, label="deadline miss (at the job end)"),
      Line2D([], [], color="#e34948", marker="x", ls="none", ms=5, label="shed job")]
fig.legend(handles=h, ncol=4, loc="upper center", fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.995))
sub = f"goal {cmd.get('goal_ms', '-')} ms after EOU detection; misses {M['misses_total'] or 0}; sheds {M['sheds_total'] or 0} (PRELIMINARY, one run)"
fig.suptitle(f"{TITLE}\n{sub}", x=0.01, y=0.925, ha="left", fontsize=9.5, color=INK)
fig.subplots_adjust(top=0.85, bottom=0.07, left=0.06, right=0.99)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=170)
    print(f"{OUT}.{ext}")
