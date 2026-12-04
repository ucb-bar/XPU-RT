#!/usr/bin/env python3
"""vq-concurrent per-core Gantt in XPU-RT's standard style (scripts/plot_k1_trace_gantt.py renderer, figstyle palette),
extended from forest_dog_vq_dlm/results/gantt/plot_vq_core_gantt.py with GPU, CPU-process and NPU HMX / HVX rows.

  plot_gantt_conc.py OUT.png T0_MS WINDOW_MS PANEL [PANEL ...]
  PANEL = "TITLE|RUNPREFIX|TABLE[|extra=PATH,...]"   extra: stu=<student walker prefix> (CPU lanes, table student_cpu),
          gmpc=<gmpc_bench trace> (NEON MPC on A78C#0-3), ut=1 (RUNPREFIX.ut.{bin,json}: HMX row + 4 HVX thread rows)
Rows: one lane per CPU core / walker NPU or GPU lane (a multi-core dispatch = one bar over the cores it held), then the
NPU's HMX unit and HVX threads (from the htp unit trace) coloured by network. Time 0 = the walker's t0 + T0_MS.
"""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import csv
import sys

XPU = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))   # this checkout
sys.path.insert(0, f"{XPU}/scripts"); sys.path.insert(0, f"{XPU}/xpu-rt")
import plot_k1_trace_gantt as G, figstyle  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

W = f"{STUDY_ROOT}/vq_concurrent"
sys.path.insert(0, f"{W}/xpurt/runtime/walker/tools")
import xw_table as xt  # noqa: E402

LABEL = {"loco": "DiffuseLoco student (NPU)", "vipl": "ViPlanner", "da2": "Depth Anything V2", "clip": "CLIPSeg", "yolo": "YOLOv8n",
         "svla": "SmolVLA chunk", "mpc": "sampling MPC (GPU)", "locoh": "DiffuseLoco student (A78C NEON fp16)",
         "mpcneon": "sampling MPC (A78C NEON)"}
ORDER = ["CLIPSeg", "Depth Anything V2", "ViPlanner", "YOLOv8n", "DiffuseLoco student (NPU)", "SmolVLA chunk",
         "sampling MPC (GPU)", "DiffuseLoco student (A78C NEON fp16)", "sampling MPC (A78C NEON)"]


def lane(c):
    if c < 4:
        return f"A78C#{c}"
    if c < 8:
        return f"A55#{c}"
    if c == 18:
        return "GPU#lane 18"
    return f"NPU#lane {c}"


def runs_of(cpus):
    cpus = sorted(cpus)
    out = [[cpus[0]]]
    for c in cpus[1:]:
        (out[-1].append(c) if c == out[-1][-1] + 1 else out.append([c]))
    return out


def walker_rows(prefix, table, base_ns, w0, w1):
    T = xt.read_table(table)
    nodes = [n["name"] for n in T["nodes"]]
    teams = {e["id"]: e["cpus"] for e in T["ents"]}
    out = []
    for r in csv.DictReader(open(f"{prefix}.0.csv")):
        s = (int(r["start_ns"]) - base_ns) / 1e3
        d = (int(r["end_ns"]) - int(r["start_ns"])) / 1e3
        if s / 1e3 > w1 or (s + d) / 1e3 < w0:
            continue
        for blk in runs_of(teams[int(r["entry"])]):
            out.append({"start_us": s - w0 * 1e3, "run_us": d, "network": LABEL.get(r["node"], r["node"]), "_lanes": [lane(c) for c in blk]})
    return out


def gmpc_rows(path, base_ns, w0, w1):
    out = []
    for ln in open(path):
        if ln.startswith("#"):
            continue
        k, rel, st, en = ln.split()[:4]
        s, d = (float(st) - base_ns) / 1e3, (float(en) - float(st)) / 1e3
        if s / 1e3 > w1 or (s + d) / 1e3 < w0:
            continue
        out.append({"start_us": s - w0 * 1e3, "run_us": d, "network": LABEL["mpcneon"], "_lanes": [lane(c) for c in range(4)]})
    return out


def ut_rows(prefix, table, w0, w1):
    sys.path.insert(0, os.environ.get("MB_HEXAGON_TOOLS", f"{STUDY_ROOT}/vq_dlm_resident/mb/harness_hexagon/tools"))
    import unittrace_walk as uw
    for t, n in (("clip@H", "clip"), ("da2@H", "da2"), ("vipl@H", "vipl"), ("yolo@H", "yolo"), ("loco@H", "loco"),
                 ("svla@H.vision", "svla"), ("svla@H.prefix", "svla"), ("svla@H.step", "svla")):
        uw.NODE_OF[t] = n
    import pickle, time
    pk = f"{prefix}.utsegs.pkl"
    if os.path.exists(pk):
        segs = pickle.load(open(pk, "rb"))
    else:
        t = time.time()
        segs = uw.load_run(table, prefix)["segs"]           # ms from the walker's t0
        pickle.dump(segs, open(pk, "wb"))
        print("unit trace loaded in %.0f s" % (time.time() - t), file=sys.stderr)
    run = {"segs": {}}
    for w in range(4):                                      # window, then merge same-network neighbours < 20 us apart
        m = []
        for s_, e_, st_, n_ in sorted(x for x in segs[w] if x[1] >= w0 and x[0] <= w1 and (x[2] == "HVX" or (x[2] == "HMX" and w == 0))):
            if m and m[-1][2] == st_ and m[-1][3] == n_ and s_ - m[-1][1] < 0.02:
                m[-1][1] = max(m[-1][1], e_)
            else:
                m.append([s_, e_, st_, n_])
        run["segs"][w] = m
    out = []
    for w in range(4):
        for s, e, st, n in run["segs"][w]:
            if e < w0 or s > w1 or n == "?":
                continue
            if st == "HMX" and w == 0:
                out.append({"start_us": (s - w0) * 1e3, "run_us": (e - s) * 1e3, "network": LABEL.get(n, n), "_lanes": ["NPU HMX#unit"], "_fast": 1})
            elif st == "HVX":
                out.append({"start_us": (s - w0) * 1e3, "run_us": (e - s) * 1e3, "network": LABEL.get(n, n), "_lanes": [f"NPU HVX#t{w}"], "_fast": 1})
    return out


def main():
    outp, w0, win = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    panels = []
    for p in sys.argv[4:]:
        f = p.split("|")
        title, prefix, table = f[0], f[1], f[2]
        extra = dict(x.split("=", 1) for x in f[3].split(",")) if len(f) > 3 and f[3] else {}
        t0 = int(next(csv.DictReader(open(f"{prefix}.0.csv")))["t0_ns"])
        rows = walker_rows(prefix, table, t0, w0, w0 + win)
        if "stu" in extra:
            rows += walker_rows(extra["stu"], f"{W}/tabs/b/student_cpu.table", t0, w0, w0 + win)
        if "gmpc" in extra:
            rows += gmpc_rows(extra["gmpc"], t0, w0, w0 + win)
        if extra.get("ut"):
            rows += ut_rows(prefix, table, w0, w0 + win)
        panels.append((title, rows, xt.read_table(table)["hyper_ms"]))
    G.lanes_for = lambda row, sched: row["_lanes"]
    G.model_of = lambda name, row=None: row["network"]
    figstyle.use()
    used = set(l for _, rows, _ in panels for r in rows for l in r["_lanes"])
    kind_order = {"A78C": 0, "A55": 1, "NPU": 2, "GPU": 3}
    def key(l):
        k, v = l.split("#")
        if k.startswith("NPU H"):
            return (4 if k == "NPU HMX" else 5, v)
        return (kind_order.get(k, 9), int(''.join(ch for ch in v if ch.isdigit()) or 0))
    LANES = sorted(used, key=key)
    lane_idx = {l: i for i, l in enumerate(LANES)}
    nets = [m for m in ORDER if any(r["network"] == m for _, rows, _ in panels for r in rows)]
    EXTRA = {"SmolVLA chunk": "#3d3d3d", "sampling MPC (GPU)": "#d9c400", "DiffuseLoco student (A78C NEON fp16)": "#9ad0f0",
             "sampling MPC (A78C NEON)": "#b8860b"}
    colours = {m: EXTRA.get(m, G._PALETTE[ORDER.index(m) % len(G._PALETTE)]) for m in nets}
    per_panel = max(24.0, 10.0 + 4.6 * len(LANES))
    fig, axes = plt.subplots(len(panels), 1, figsize=(figstyle.DOUBLE_COL, len(panels) * per_panel * figstyle.MM), sharex=True,
                             squeeze=False)
    axes = axes[:, 0]
    for lab, ax, (title, rows, H) in zip("abcdefgh", axes, panels):
        G.draw(ax, [r for r in rows if not r.get("_fast")], {}, lane_idx, win, colours, {"frame": 100.0})
        grp = {}
        for r in rows:                                     # unit-trace rows: one broken_barh per (lane, network)
            if r.get("_fast"):
                grp.setdefault((r["_lanes"][0], r["network"]), []).append((r["start_us"] / 1e3, max(r["run_us"] / 1e3, 0.02)))
        for (l, net), spans in grp.items():
            ax.broken_barh(spans, (lane_idx[l] - 0.42, 0.84), facecolors=colours.get(net, "#777777"), linewidth=0)
        ax.set_yticklabels([l.replace("#", " ") for l in LANES], fontsize=5.5)
        ax.set_title(title, loc="left", pad=2, fontsize=6.5)
        ax.text(-0.075, 1.16, lab, transform=ax.transAxes, fontsize=8, fontweight="bold", va="top", ha="right")
    axes[-1].set_xlabel(f"Time on the VENTUNO Q from t0 + {w0:g} ms (ms); NPU lanes are queues on one serial NPU")
    h = [Patch(facecolor=colours[m], label=m) for m in nets] + \
        [plt.Line2D([], [], color=G.C_DEADLINE, lw=0.6, ls=(0, (2, 2)), label="frame releases (100 ms)")]
    axes[0].legend(handles=h, ncol=min(4, len(h)), frameon=False, loc="lower left", bbox_to_anchor=(0, 1.22), fontsize=5.5)
    fig.tight_layout(rect=(0.01, 0, 1, 0.98))
    for ext in ("png", "pdf"):
        p = os.path.splitext(outp)[0] + "." + ext
        fig.savefig(p, bbox_inches="tight", pad_inches=0.03, dpi=220)
        print(p)


if __name__ == "__main__":
    main()
