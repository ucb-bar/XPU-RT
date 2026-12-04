#!/usr/bin/env python3
"""vq-integ per-core Gantt (plot_vq_core_gantt.py style: XPU-RT's plot_k1_trace_gantt renderer, one lane per CPU core,
the NPU and the GPU as one lane each; a team dispatch is one bar over its cores).
usage: plot_gantt.py OUT_PREFIX EPOCH0 NFRAMES TITLE::TABLE::TRACE.csv [...]"""
import os
import csv
import sys
XPU = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))   # this checkout
sys.path.insert(0, f"{XPU}/scripts"); sys.path.insert(0, f"{XPU}/xpu-rt")
import plot_k1_trace_gantt as G  # noqa: E402
import figstyle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUT, EP0, NF = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ARMS = [a.split("::") for a in sys.argv[4:]]
LABEL = {"loco": "DiffuseLoco policy", "viplanner": "ViPlanner", "da2": "Depth Anything V2", "clipseg": "CLIPSeg",
         "yolo": "YOLOv8n", "svla": "SmolVLA chunk", "mpc": "sampling MPC", "map": "elevation map", "stu": "DiffuseLoco policy",
         "vad": "Silero VAD", "asr": "Whisper ASR", "warm": "warm", "wenc": "Whisper encoder"}


def lane(c):
    return f"A78C#{c}" if c < 4 else f"A55#{c}" if c < 8 else "NPU" if c in (16, 17, 19, 20, 21) else "GPU" if c == 18 else f"lane {c}"


def read_table(p):
    hyper, teams = None, {}
    for ln in open(p):
        t = ln.split()
        if not t:
            continue
        if t[0] == "hyper_ms":
            hyper = float(t[1])
        elif t[0] == "e":
            n = int(t[14]); teams[int(t[1])] = [int(x) for x in t[15:15 + n]]
    return hyper, teams


def runs(cpus):
    cpus = sorted(cpus); out = [[cpus[0]]]
    for c in cpus[1:]:
        (out[-1].append(c) if c == out[-1][-1] + 1 and c < 16 else out.append([c]))
    return out


def rows(table, trace):
    H, teams = read_table(table)
    rr = list(csv.DictReader(open(trace)))
    base = int(rr[0]["t0_ns"]) + EP0 * H * 1e6
    out, used = [], set()
    for r in rr:
        ep = int(r["epoch"])
        if not (EP0 <= ep < EP0 + NF):
            continue
        s = (int(r["start_ns"]) - base) / 1e3; d = (int(r["end_ns"]) - int(r["start_ns"])) / 1e3
        for blk in runs(teams[int(r["entry"])]):
            ls = [lane(c) for c in blk]; used.update(ls)
            out.append({"start_us": s, "run_us": d, "network": LABEL.get(r["node"], r["node"]), "_lanes": ls})
    return out, used, H


G.lanes_for = lambda row, sched: row["_lanes"]
figstyle.use()
loaded = [(t, *rows(tb, tr)) for t, tb, tr in ARMS]
order = [f"A78C#{i}" for i in range(4)] + [f"A55#{i}" for i in range(4, 8)] + ["NPU", "GPU"]
LANES = [l for l in order if any(l in u for _, _, u, _ in loaded)]
lane_idx = {l: i for i, l in enumerate(LANES)}
models = sorted({r["network"] for _, rw, _, _ in loaded for r in rw})
colours = {m: G._PALETTE[i % len(G._PALETTE)] for i, m in enumerate(models)}
H = loaded[0][3]; Wms = NF * H
per_panel = max(20.0, 8.0 + 3.6 * len(LANES))
fig, axes = plt.subplots(len(loaded), 1, figsize=(figstyle.DOUBLE_COL, len(loaded) * per_panel * figstyle.MM), sharex=True, squeeze=False)
axes = axes[:, 0]
for lab, ax, (title, rws, _, _) in zip("abcdefgh", axes, loaded):
    G.draw(ax, rws, {}, lane_idx, Wms, colours, {"frame": H})
    ax.set_title(title, loc="left", pad=2)
    ax.text(-0.075, 1.16, lab, transform=ax.transAxes, fontsize=8, fontweight="bold", va="top", ha="right")
axes[-1].set_xlabel(f"Time on the VENTUNO Q from the release of frame {EP0} (ms)")
h = [Patch(facecolor=colours[m], label=m) for m in models] + \
    [plt.Line2D([], [], color=G.C_DEADLINE, lw=0.6, ls=(0, (2, 2)), label=f"frame releases ({H:g} ms)")]
axes[0].legend(handles=h, ncol=min(len(h), 6), frameon=False, loc="lower left", bbox_to_anchor=(0, 1.22))
fig.tight_layout(rect=(0.01, 0, 1, 0.98))
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", bbox_inches="tight", pad_inches=0.03, dpi=220); print(f"{OUT}.{ext}")
