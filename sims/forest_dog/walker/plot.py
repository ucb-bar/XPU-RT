"""plot.py WORKDIR OUTDIR: forest_dog on the canonical XPU-RT walker (VENTUNO Q HTP), planned schedule vs measured
execution.

Reads the walker tables (WORKDIR/stage/tabs/<arm>.table) and the walker traces (WORKDIR/out/out/<arm>_r<k>.0.csv:
start_ns / end_ns per job, t0_ns = release of frame 0; frame k is released at k * hyper_ms). Writes to OUTDIR
  gantt_<arm>.png     planned (table) above measured (trace), three consecutive frames of one run
  gantt_all.png       the three arms stacked, same frames
  response.png        response time (job end - frame release) per network and arm, every measured frame of every run
  summary.json        per arm and network: p50 / p99 / max response, planned response, deadline misses, start lateness
"""
import csv, glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = sys.argv[1] if len(sys.argv) > 1 else "."       # work dir ($VQ_WALKER)
OUT = os.path.join(HERE, "out", "out")
DEST = sys.argv[2] if len(sys.argv) > 2 else HERE
ARMS = {  # arm -> (table, run globs, title)
    "baseline": ("baseline", ["baseline_r[0-9]"], "Baseline: one NPU lane per network, all released with the frame"),
    "xpurt": ("xpurt", ["xpurt_r[0-9]"], "XPU-RT schedule ({forest_dog_vq}, every deadline 100 ms)"),
    "xpurt_y10": ("xpurt_y10", ["xpurt_y10_r[0-9]"], "XPU-RT schedule ({forest_dog_vq_y10}, YOLO deadline 10 ms)"),
}


def solver(spec):   # the solver the scheduler's auto picker chose (plan.sh's solve log)
    try:
        line = [l for l in open(os.path.join(HERE, f"solve_{spec}.log")) if "auto: selected" in l][-1]
        return line.split("'")[1].upper().replace("_", "-")
    except (OSError, IndexError):
        return "auto"


for _a, (_t, _g, _title) in list(ARMS.items()):
    ARMS[_a] = (_t, _g, _title.format(forest_dog_vq=solver("forest_dog_vq"), forest_dog_vq_y10=solver("forest_dog_vq_y10")))
NETS = ["yolo", "clipseg", "da2", "viplanner"]
ALL = NETS + ["loco"]
LABEL = {"loco": "Diffusion policy (5 steps)", "yolo": "YOLOv8n", "clipseg": "CLIPSeg", "da2": "Depth Anything V2", "viplanner": "ViPlanner"}
SHORT = {"loco": "DP", "yolo": "YOLO", "clipseg": "CLIPSeg", "da2": "DA-V2", "viplanner": "ViPl"}
COLOR = {"loco": "#6a4ce2", "clipseg": "#257de0", "da2": "#f47230", "viplanner": "#00b894", "yolo": "#f2a600"}   # validated categorical
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LANE_NAME = {16: "NPU lane 16", 17: "NPU lane 17", 19: "NPU lane 19", 20: "NPU lane 20"}


sys.path.insert(0, os.environ["VQ_TOOLS"])
import mm_tools as mt  # noqa: E402  (MMTABLE reader of the walker's table format)


def read_table(path):
    R = mt.read_table(path)
    nodes = [(n, P, D) for n, _, P, D in R["nodes"]]
    ents = [{"node": nodes[e["node"]][0], "inst": e["inst"], "start": e["start"], "dur": e["dur"], "rel": e["rel"],
             "dl": e["dl"], "lane": e["cpus"][0]} for e in R["ents"]]
    return {"hyper": R["hyper_ms"], "warm": R["warm"], "nodes": nodes, "ents": ents}


def read_trace(path):
    R = list(csv.DictReader(open(path)))
    t0 = int(R[0]["t0_ns"])
    return [{"epoch": int(r["epoch"]), "node": r["node"], "start": (int(r["start_ns"]) - t0) / 1e6,
             "end": (int(r["end_ns"]) - t0) / 1e6, "status": int(r["status"])} for r in R]


def runs(arm):
    fs = []
    for g in ARMS[arm][1]:
        fs += sorted(glob.glob(os.path.join(OUT, g + ".0.csv")))
    return fs


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def bar(ax, y, x0, x1, node, h=0.62, label=True):
    ax.barh(y, x1 - x0, left=x0, height=h, color=COLOR[node], edgecolor="white", linewidth=1.0)
    if not label:
        return
    if x1 - x0 >= 9:
        ax.text((x0 + x1) / 2, y, SHORT[node], ha="center", va="center", fontsize=7, color=INK)
    elif x1 - x0 >= 4.5:
        ax.text((x0 + x1) / 2, y, SHORT[node], ha="center", va="center", fontsize=5.5, color=INK)
    else:   # narrow job: label above the bar, in text ink
        ax.text((x0 + x1) / 2, y + h / 2 + 0.05, SHORT[node], ha="center", va="bottom", fontsize=6, color=INK2)


def gantt_rows(ax_p, ax_m, arm, frames, trace_file):
    T = read_table(os.path.join(HERE, "stage", "tabs", ARMS[arm][0] + ".table"))
    H = T["hyper"]
    lanes = sorted({e["lane"] for e in T["ents"]})
    lane_of = {e["node"]: e["lane"] for e in T["ents"]}
    tr = [r for r in read_trace(trace_file) if r["epoch"] in frames]
    f0 = frames[0] * H
    for ax, kind in ((ax_p, "planned"), (ax_m, "measured")):
        ys = {l: i for i, l in enumerate(reversed(lanes))}
        for k in frames:
            ax.axvline(k * H - f0, color=INK2, lw=0.8, ls=(0, (2, 2)))
        if kind == "planned":
            jobs = [(e["lane"], k * H + e["start"] - f0, k * H + e["start"] + e["dur"] - f0, e["node"])
                    for k in frames for e in T["ents"]]
        else:
            jobs = [(lane_of[r["node"]], r["start"] - f0, r["end"] - f0, r["node"]) for r in tr]
        for ln, x0, x1, nd in jobs:
            crowded = x1 - x0 < 4.5 and any(o is not None and l2 == ln and 0 < abs(b0 - x0) < 4.5 and b1 - b0 < 4.5
                                            for l2, b0, b1, _ in jobs for o in [nd])
            bar(ax, ys[ln], x0, x1, nd, label=not crowded)
        ax.set_yticks(list(ys.values()))
        ax.set_yticklabels([LANE_NAME.get(l, str(l)) for l in ys], fontsize=7.5, color=INK2)
        ax.set_ylim(-0.6, len(lanes) - 0.15)
        ax.set_xlim(-3, len(frames) * H + 3)
        style(ax)
        ax.text(-0.01, 1.04, kind, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5, color=INK,
                fontweight="bold")
    return len(lanes)


def legend(fig, y):
    ns = [n for n in ALL if n in LEG]
    hs = [plt.Rectangle((0, 0), 1, 1, color=COLOR[n]) for n in ns]
    fig.legend(hs, [LABEL[n] for n in ns], loc="upper center", bbox_to_anchor=(0.5, y), ncol=5, frameon=False,
               fontsize=8.5, labelcolor=INK, handlelength=1.2)


LEG = set(NETS)


def gantt(arms, frames, out, title):
    lanes = {a: len({e["lane"] for e in read_table(os.path.join(HERE, "stage", "tabs", ARMS[a][0] + ".table"))["ents"]})
             for a in arms}
    hr = []
    for a in arms:
        hr += [0.5 + 0.38 * lanes[a]] * 2
    fig, axs = plt.subplots(len(hr), 1, figsize=(10, 0.9 + sum(hr) * 0.95), sharex=True,
                            gridspec_kw={"height_ratios": hr, "hspace": 0.75})
    axs = np.atleast_1d(axs)
    for i, a in enumerate(arms):
        tf = runs(a)[0]
        gantt_rows(axs[2 * i], axs[2 * i + 1], a, frames, tf)
        axs[2 * i].set_title(ARMS[a][2] + f"   (run {os.path.basename(tf).split('.')[0]})", loc="left", fontsize=9.5,
                             color=INK, pad=16)
    axs[-1].set_xlabel(f"ms from the release of frame {frames[0]} (dashed lines: a new camera frame every 100 ms)",
                       fontsize=8.5, color=INK2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11.5, color=INK, y=1.0 + 0.30 / fig.get_figheight())
    legend(fig, -0.45 / fig.get_figheight())
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def summary():
    S = {}
    for a in ARMS:
        if not runs(a):
            continue
        T = read_table(os.path.join(HERE, "stage", "tabs", ARMS[a][0] + ".table"))
        H, warm = T["hyper"], T["warm"]
        plan_end = {e["node"]: e["start"] + e["dur"] for e in T["ents"]}
        plan_start = {e["node"]: e["start"] for e in T["ents"]}
        dl = {n: D for n, _, D in T["nodes"]}
        resp, late, n_runs = {n: [] for n in NETS}, {n: [] for n in NETS}, 0
        bad = 0
        for f in runs(a):
            n_runs += 1
            for r in read_trace(f):
                if r["epoch"] < warm:
                    continue
                bad += r["status"] != 0
                rel = r["epoch"] * H
                resp[r["node"]].append(r["end"] - rel)
                late[r["node"]].append(r["start"] - rel - plan_start[r["node"]])
        S[a] = {"runs": n_runs, "bad_status": bad, "nets": {}}
        for n in NETS:
            v = np.array(resp[n])
            S[a]["nets"][n] = {"frames": int(len(v)), "planned_resp_ms": round(plan_end[n], 2),
                               "p50_ms": round(float(np.median(v)), 2), "p99_ms": round(float(np.percentile(v, 99)), 2),
                               "max_ms": round(float(v.max()), 2), "deadline_ms": dl[n],
                               "misses": int((v > dl[n] + 1e-6).sum()),
                               "start_late_p50_ms": round(float(np.median(late[n])), 2)}
        S[a]["_resp"] = resp
    return S


def response_plot(S, out):
    arms = [a for a in ARMS if a in S]
    names = {"baseline": "Baseline", "xpurt": "XPU-RT\ndefault", "xpurt_y10": "XPU-RT\nYOLO 10 ms"}
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.6), sharey=False, gridspec_kw={"wspace": 0.35})
    for ax, n in zip(axs, NETS):
        data = [S[a]["_resp"][n] for a in arms]
        bp = ax.boxplot(data, widths=0.5, whis=(1, 99), showfliers=False, patch_artist=True,
                        medianprops={"color": INK, "lw": 1.6}, boxprops={"facecolor": COLOR[n], "edgecolor": COLOR[n]},
                        whiskerprops={"color": INK2}, capprops={"color": INK2})
        for i, a in enumerate(arms):
            m = S[a]["nets"][n]
            ax.text(i + 1, m["p99_ms"], f" {m['p50_ms']:.1f}", ha="left", va="bottom", fontsize=7, color=INK)
            ax.plot([i + 0.7, i + 1.3], [m["planned_resp_ms"]] * 2, color=INK, lw=1.0, ls=(0, (1.5, 1.5)))
        ax.set_xticks(range(1, len(arms) + 1))
        ax.set_xticklabels([names[a] for a in arms], fontsize=7.5, color=INK2)
        ax.set_title(LABEL[n], fontsize=9.5, color=INK, loc="left")
        ax.set_ylim(0, max(max(max(d) for d in data) * 1.12, 10))
        style(ax)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("response time, ms\n(job end - frame release)", fontsize=8.5, color=INK2)
    fig.suptitle("Response time per network on the VENTUNO Q NPU (boxes: p25-p75, whiskers: p1-p99, label: median; "
                 "dotted: planned)", x=0.01, ha="left", fontsize=10, color=INK)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    frames = [100, 101, 102]
    for a in ARMS:
        if runs(a):
            gantt([a], frames, os.path.join(DEST, f"gantt_{a}.png"),
                  "forest_dog networks on the VENTUNO Q through the XPU-RT walker: planned vs measured")
    present = [a for a in ARMS if runs(a)]
    gantt(present, frames, os.path.join(DEST, "gantt_all.png"),
          "forest_dog networks on the VENTUNO Q through the XPU-RT walker: planned vs measured")
    S = summary()
    response_plot(S, os.path.join(DEST, "response.png"))
    json.dump({a: {k: v for k, v in s.items() if k != "_resp"} for a, s in S.items()}, open(os.path.join(DEST, "summary.json"), "w"), indent=1)
    print(json.dumps({a: {k: v for k, v in s.items() if k != "_resp"} for a, s in S.items()}, indent=1))
