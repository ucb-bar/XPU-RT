#!/usr/bin/env python3
"""vq-integ2 board-in-the-loop Gantt: the walker's per-entry trace (student on the NPU, map) and the served plans from the
client's per-plan board timing (arrival -> job start -> plan done, board CLOCK_MONOTONIC = the trace's clock), one lane per
device; the split's plan is drawn on the A78C team and the GPU.
  bil_gantt.py OUT.png WINDOW_MS TITLE::TRACE.csv::RESULT.json[::EPISODE[::PLAN_INDEX]] [...]"""
import csv, json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT, WIN = sys.argv[1], float(sys.argv[2])
arms = [a.split("::") for a in sys.argv[3:]]
fig, axs = plt.subplots(len(arms), 1, figsize=(12, 1.9 * len(arms)), squeeze=False)
C = {"stu": "#1f77b4", "map": "#e69f00", "mpc": "#009e73", "wait": "#bbbbbb"}
for ax, a in zip(axs[:, 0], arms):
    title, tr, res = a[:3]; ep = int(a[3]) if len(a) > 3 else 0; k = int(a[4]) if len(a) > 4 else 50
    R = json.load(open(res)); P = R["episodes"][ep]["plans"]; p = P[k]
    t0 = p["t_arr_ns"] - 0.25 * WIN * 1e6; t1 = t0 + WIN * 1e6
    lanes = ["NPU", "GPU", "A78C 0-3", "A78C 3 / A55 4"]
    y = {l: i for i, l in enumerate(lanes)}
    for r in csv.DictReader(open(tr)):
        if r["status"] != "0" or r["node"] == "mpc": continue
        s, e = int(r["start_ns"]), int(r["end_ns"])
        if e < t0 or s > t1: continue
        ln = "NPU" if r["node"] == "stu" else "A78C 3 / A55 4"
        ax.broken_barh([((s - t0) / 1e6, (e - s) / 1e6)], (y[ln] - 0.35, 0.7), color=C[r["node"]])
    for q in P:
        a_, d_ = q["t_arr_ns"], q["t_done_ns"]
        if d_ < t0 or a_ > t1: continue
        st = d_ - q["exec_ms"] * 1e6
        for ln in (["A78C 0-3", "GPU"] if "@S" in title else ["GPU"]):
            ax.broken_barh([((a_ - t0) / 1e6, (st - a_) / 1e6)], (y[ln] - 0.12, 0.24), color=C["wait"])
            ax.broken_barh([((st - t0) / 1e6, q["exec_ms"])], (y[ln] - 0.35, 0.7), color=C["mpc"])
        ax.axvline((a_ - t0) / 1e6, color="#d55e00", lw=0.8, ls=":")
    ax.set_yticks(range(len(lanes))); ax.set_yticklabels(lanes); ax.set_xlim(0, WIN); ax.set_title(title, loc="left", fontsize=10)
axs[-1, 0].set_xlabel("time on the VENTUNO Q (ms)")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
fig.legend(handles=[Patch(color=C["stu"], label="DiffuseLoco policy (NPU)"), Patch(color=C["map"], label="elevation map"),
                    Patch(color=C["mpc"], label="sampling MPC plan"), Patch(color=C["wait"], label="request waiting for the job"),
                    Line2D([], [], color="#d55e00", ls=":", label="plan request arrives")], ncol=5, loc="upper center", fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT, dpi=130); print(OUT)
