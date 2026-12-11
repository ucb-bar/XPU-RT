#!/usr/bin/env python3
"""case-tables: real-time Gantt of one episode replay on the VENTUNO Q (mk_episode.py -> board run -> analyze_case.py; style
of loco_compound/gantt_lc.py): rows A78C 0-3, A55 4-5, GPU, NPU; colour = task; table switches dashed; deadline misses and
sheds marked; the whole episode on top (board-mode band + NPU busy per 100 ms), four 200 ms windows below (trail, support,
the command composite, a table switch).
  gantt_episode.py RUNDIR TAG SET TITLE OUT_PREFIX   (RUNDIR/TAG_records.json + TAG_metrics.json, tables/stage/tabs/SET/seq.json)"""
import collections, json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

RUN, TAG, SET, TITLE, OUT = sys.argv[1:6]
R = json.load(open(f"{RUN}/{TAG}_records.json"))
M = json.load(open(f"{RUN}/{TAG}_metrics.json"))
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CAT = [("policy", "DiffuseLoco dg5 ft3 student (NPU)"), ("depth", "Depth Anything V2"), ("seg", "CLIPSeg"), ("vipl", "ViPlanner"),
       ("sup", "support net, DINOv2-S"), ("mpc", "MPC v4 (split: A78C + GPU)"), ("lang", "command: ASR, parser, grounding (hatched)"),
       ("svc", "elevation map / VAD")]
COL = {k: PAL[i] for i, (k, _) in enumerate(CAT)}
CATOF = {"stu": "policy", "da2": "depth", "da2m": "depth", "da2s": "depth", "clips": "seg", "clip": "seg", "vipl": "vipl", "sup": "sup",
         "mpc": "mpc", "mpcg": "mpc", "asr": "lang", "wenc": "lang", "q": "lang", "qh": "lang", "gnd": "lang", "map": "svc", "vad": "svc"}
MODEC = {"E": "#bdbcb6", "V": "#7fc3e0", "G": "#e0c07a", "X": "#b9a0dc"}
ROWS = ["A78C 0", "A78C 1", "A78C 2", "A78C 3", "A55 4", "A55 5", "GPU", "NPU"]
Y = {r: len(ROWS) - 1 - i for i, r in enumerate(ROWS)}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"


def rows_of(r):
    c = r["cpus"]
    if 16 in c:
        return ["NPU"]
    if 18 in c:
        return ["GPU"]
    return [f"A78C {x}" if x < 4 else f"A55 {x}" for x in c] + (["GPU"] if r["model"].endswith("@S") else [])


def draw(ax, a, b, scale, lw_min=0.0):
    bars = collections.defaultdict(list)
    for r in R:
        if r["status"] == 2 or r["e"] < a or r["s"] > b:
            continue
        for row in rows_of(r):
            if row in Y:
                bars[(row, CATOF.get(r["node"], "svc"), "////" if r["node"] == "gnd" else None)].append(
                    ((max(r["s"], a) - a) * scale, max((min(r["e"], b) - max(r["s"], a)) * scale, lw_min)))
    for (row, cat, ht), xs in bars.items():
        ax.broken_barh(xs, (Y[row] - 0.36, 0.72), facecolors=COL[cat], edgecolors="none", hatch=ht, linewidth=0)
    for r in R:
        if r["miss"] and a <= r["e"] <= b:
            ax.plot([(r["e"] - a) * scale], [Y[rows_of(r)[0]] + 0.5], marker="v", ms=4, color=INK, mec="white", mew=0.4, zorder=5)
        if r["status"] == 2 and a <= r["s"] <= b:
            ax.plot([(r["s"] - a) * scale], [Y[rows_of(r)[0]] + 0.5], marker="x", ms=5, color="#e34948", zorder=5)
    for p in PH[1:]:
        if a < p["t0"] < b:
            ax.axvline((p["t0"] - a) * scale, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
    ax.set_yticks([Y[r] for r in ROWS]); ax.set_yticklabels(ROWS, fontsize=7, color=MUTED); ax.set_ylim(-0.6, len(ROWS) - 0.4)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(axis="x", colors=MUTED, labelsize=7); ax.tick_params(axis="y", length=0)


PH = M["phases"]
END = PH[-1]["t1"]
fig = plt.figure(figsize=(15, 8.6))
gs = fig.add_gridspec(3, 4, height_ratios=[0.35, 1.3, 1.0], hspace=0.5, wspace=0.25)
ax0 = fig.add_subplot(gs[0, :])
for p in PH:
    ax0.axvspan(p["t0"], p["t1"], ymin=0.0, ymax=1.0, color=MODEC[p["phase"][0]], alpha=0.35 if not p["phase"].endswith("C") else 0.8, lw=0)
nb = int(END / 0.1)
npu = []
for k in range(nb):
    a, b = k * 0.1, (k + 1) * 0.1
    iv = sorted((max(r["s"], a), min(r["e"], b)) for r in R if 16 in r["cpus"] and r["status"] not in (2, 4) and r["e"] > a and r["s"] < b)
    tot, cs, ce = 0.0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            tot += (ce - cs) if cs is not None else 0.0; cs, ce = s, e
        else:
            ce = max(ce, e)
    tot += (ce - cs) if cs is not None else 0.0
    npu.append(tot / 0.1)
ax0.plot([(k + 0.5) * 0.1 for k in range(nb)], npu, color=INK, lw=0.6)
ax0.axhline(0.91, color="#e34948", lw=0.6, ls=":")
ax0.set_xlim(0, END); ax0.set_ylim(0, 1.05); ax0.set_ylabel("NPU busy\n/ 100 ms", fontsize=7, color=MUTED)
ax0.tick_params(labelsize=7, colors=MUTED)
for s in ("top", "right"):
    ax0.spines[s].set_visible(False)
ax = fig.add_subplot(gs[1, :])
draw(ax, 0.0, END, 1.0)
ax.set_xlim(0, END); ax.set_xlabel("time on the VENTUNO Q (s) = episode time; a-d: the 200 ms windows below", fontsize=8, color=MUTED)


def first(pred, off):
    for p in PH:
        if pred(p) and p["t1"] - p["t0"] > off + 0.2:
            return round(p["t0"] + off, 2)
    return None


cphase = [p for p in PH if p["phase"].endswith("C")]
sw = [p for p in PH[1:] if not p["phase"].endswith("C")]
INS = [("trail E", first(lambda p: p["phase"] == "E", 2.0)),
       ("support " + ("X" if any(p["phase"] == "X" for p in PH) else "V"), first(lambda p: p["phase"] in ("V", "X"), 2.0)),
       (f"{cphase[0]['phase'][0]}+C (parser)" if cphase else "command", round(cphase[0]["t0"] + 0.9, 2) if cphase else None),
       ("table switch", round(sw[1]["t0"] - 0.1, 2) if len(sw) > 1 else None)]
INS = [(l, a) for l, a in INS if a is not None]
for i, (lab, a) in enumerate(INS):
    b = a + 0.2
    ax.annotate("abcd"[i], xy=((a + b) / 2, -0.55), xytext=((a + b) / 2, -1.7), ha="center", fontsize=8, fontweight="bold", color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.6), annotation_clip=False)
    axi = fig.add_subplot(gs[2, i])
    draw(axi, a, b, 1e3, lw_min=0.05)
    axi.set_xlim(0, 200); axi.set_xticks([0, 50, 100, 150, 200])
    axi.set_title(f"{'abcd'[i]}  {lab}: {a:.2f}-{b:.2f} s", loc="left", fontsize=8, color=INK)
    axi.set_xlabel("ms in the window", fontsize=7, color=MUTED)
    if i:
        axi.set_yticklabels([])
h = [Patch(facecolor=COL[k], label=l) for k, l in CAT]
h += [Patch(facecolor=MODEC[k], alpha=0.5, label=f"board mode {k}") for k in "EVGX"]
h += [Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="table switch"),
      Line2D([], [], color=INK, marker="v", ls="none", ms=5, label="deadline miss"), Line2D([], [], color="#e34948", marker="x", ls="none", ms=5, label="shed")]
fig.legend(handles=h, ncol=5, loc="upper center", fontsize=7.2, frameon=False, bbox_to_anchor=(0.5, 0.995))
cm = (cphase[0].get("command") or {}) if cphase else {}
mt = M["misses_total"] or {}; st_ = M["sheds_total"] or {}; ft = M["failed_total"] or {}
sub = (f"command goal {cm.get('goal_ms', '-')} ms after EOU detection; deadline misses {sum(mt.values())} {mt or ''}; sheds {sum(st_.values())} {st_ or ''}; "
       f"failed events {sum(ft.values())} (PRELIMINARY, one board run)")
fig.suptitle(f"{TITLE}\n{sub}", x=0.01, y=0.915, ha="left", fontsize=9.5, color=INK)
fig.subplots_adjust(top=0.84, bottom=0.07, left=0.06, right=0.99)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=170)
    print(f"{OUT}.{ext}")
