#!/usr/bin/env python3
"""Figures for the fidelity case study (SoC + scheduling side). Output: /scratch/dima/fidelity_sched/figs/*.png|pdf
  1 fig_det_cost.*       detector cycles vs width (measured FireSim points, model v2 lines) on gemmini / saturn
  2 fig_mpc_iters.*      MPC6 ADMM cycles vs iterations (FireSim, Rocket vs Saturn)
  3 fig_soc_proposal.*   detector cycles per width on proposed SoC configs (estimates) + fidelity range
  4 fig_policies.*       delivered value / misses vs co-runner load: overrun, shed, truncate (sim + FireSim points)
"""
import json, os, sys, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/scratch/dima/fidelity_sched/figs"
os.makedirs(OUT, exist_ok=True)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                     "legend.frameon": False, "savefig.dpi": 200})
CT = json.load(open("/scratch/dima/fidelity_sched/costs/cost_table.json"))
E = CT["entries"]


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig)
    print("wrote", f"{OUT}/{name}.png")


def fig_det_cost():
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.4))
    W = [0.25, 0.5, 0.75, 1.0]
    for ax, unit, title in ((axs[0], "gemmini", "Gemmini (+RVV glue)"), (axs[1], "saturn", "Saturn RVV only")):
        for i, res in enumerate(["160x128", "128x96", "96x64"]):
            ys, meas = [], []
            for w in W:
                e = next(x for x in E if x["task"] == "det" and x["unit"] == unit and x["variant"] == f"w{w:.2f}_r{res}_b8")
                y = e.get("model_cycles", e["cycles"]) if e["evidence"] == "MEASURED" else e["cycles"]
                ys.append(y / 1e6)
                if e["evidence"] == "MEASURED":
                    meas.append((w, e["cycles"] / 1e6))
            ax.plot(W, ys, color=C[i], label=f"{res} model")
            if meas:
                ax.plot(*zip(*meas), "o", ms=5, color=C[i], mec="white", mew=1.5, label=f"{res} FireSim")
        ax.set_title(title, color=INK, fontsize=8)
        ax.set_xlabel("detector width multiplier")
        ax.set_xticks(W)
        ax.set_ylim(bottom=0)
    axs[0].set_ylabel("cycles per frame (M)")
    axs[0].legend(fontsize=6.5, loc="upper left")
    save(fig, "fig_det_cost")


def fig_mpc():
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    for i, (unit, lab) in enumerate((("rocket", "Rocket scalar FPU"), ("saturn", "Saturn RVV"))):
        p = CT["mandatory_optional"]["mpc"]["per_iter"][unit]
        x = np.arange(1, 31)
        ax.plot(x, (p["fixed"] + p["per_iter"] * x) / 1e3, color=C[i], label=f"{lab}: {p['fixed']/1e3:.0f}k + {p['per_iter']/1e3:.1f}k/iter")
        px, py = zip(*p["points"])
        ax.plot(px, np.array(py) / 1e3, "o", ms=5, color=C[i], mec="white", mew=1.5)
    ax.set_yscale("log")
    ax.set_xlabel("ADMM iterations (MPC6, N=12, 16 states)")
    ax.set_ylabel("cycles per solve (k)")
    ax.legend(fontsize=6.5, loc="lower right")
    save(fig, "fig_mpc_iters")


def fig_soc():
    p = "/scratch/dima/fidelity_sched/costs/soc_proposal.json"
    if not os.path.exists(p):
        return
    S = json.load(open(p))["configs"]
    names = ["base", "g32", "gspad", "dma", "tcm", "next16", "next32"]
    lab = {"base": "baseline (meas.)", "g32": "32x32 mesh", "gspad": "global spad", "dma": "DMA engine",
           "tcm": "Saturn TCM", "next16": "proposed 16x16", "next32": "proposed 32x32"}
    W = [0.25, 0.5, 0.75, 1.0]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.4), gridspec_kw=dict(width_ratios=[1.4, 1]))
    for i, n in enumerate(names):
        y = [S[n]["det_cycles"][f"w{w:.2f}_b8"] / 1e6 for w in W]
        axs[0].plot(W, y, color=C[i], label=lab[n], lw=2 if n.startswith(("base", "next")) else 1.2)
    if "w1.00_b4" in S["next16"]["det_cycles"]:
        axs[0].plot(W, [S["next16"]["det_cycles"][f"w{w:.2f}_b4"] / 1e6 for w in W], "--", color=C[5], lw=1.2, label="proposed 16x16 int4")
    axs[0].set_xticks(W); axs[0].set_xlabel("detector width multiplier"); axs[0].set_ylabel("cycles per frame (M)")
    axs[0].set_ylim(bottom=0); axs[0].legend(fontsize=6, ncol=2, loc="upper left")
    rng = [S[n]["fidelity_range"] for n in names]
    spd = [S[n]["speedup_w1"] for n in names]
    axs[1].barh(range(len(names)), rng, color=C[0], height=0.6)
    for k, (r, s) in enumerate(zip(rng, spd)):
        axs[1].text(r + 0.05, k, f"{r:.2f}x  (w1.0 {s:.2f}x faster)", va="center", fontsize=6, color=INK)
    axs[1].set_yticks(range(len(names))); axs[1].set_yticklabels([lab[n] for n in names], fontsize=6.5)
    axs[1].invert_yaxis(); axs[1].set_xlabel("cost range w1.0 / w0.25"); axs[1].set_xlim(0, max(rng) * 1.9)
    axs[1].grid(axis="y", visible=False)
    save(fig, "fig_soc_proposal")


def fig_policies():
    files = [("/scratch/dima/fidelity_sched/costs/policy_sweep_taskset_anytime_det.json", "-", "any-width det"),
             ("/scratch/dima/fidelity_sched/costs/policy_sweep.json", ":", "slimmable det")]
    files = [f for f in files if os.path.exists(f[0])]
    if not files:
        return
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.4))
    for path, ls, tag in files:
        D = json.load(open(path))
        for i, pol in enumerate(("overrun", "shed", "truncate")):
            x = [r["burst_hz"] for r in D["sim"]]
            axs[0].plot(x, [r[pol]["value_frac"] for r in D["sim"]], ls, color=C[i], label=f"{pol}, {tag} ({D['f_mhz']:.0f} MHz)")
            axs[1].plot(x, [r[pol]["shed_any"] + r[pol]["miss_any"] for r in D["sim"]], ls, color=C[i])
            fs = [r for r in D.get("firesim", []) if pol in r]
            if fs:
                axs[0].plot([r["burst_hz"] for r in fs], [r[pol]["value_frac"] for r in fs], "o", ms=5, color=C[i], mec="white", mew=1.5)
                axs[1].plot([r["burst_hz"] for r in fs], [r[pol]["shed_any"] + r[pol]["miss_any"] for r in fs], "o", ms=5, color=C[i], mec="white", mew=1.5)
        bm = D["burst_ms"]
    axs[0].set_ylabel("delivered value / planned"); axs[1].set_ylabel("jobs shed or late (fraction)")
    for ax in axs:
        ax.set_xlabel(f"co-runner bursts per s ({bm:.0f} ms each)")
    axs[0].legend(fontsize=5.5, loc="lower left")
    save(fig, "fig_policies")


def fig_breakdown(f_mhz=100.0, frame_ms=40.0):
    """Per-stage cost per 40 ms camera frame at the declared operating point (one tile, f_mhz), mandatory vs full."""
    L = CT["lookup"]; ms = lambda c: c / (f_mhz * 1e3)
    stages = [("detector CNN (Gemmini)", "det|w0.25_r160x128_b8|gemmini", "det|w1.00_r160x128_b8|gemmini", 1),
              ("heatmap decode (Rocket)", "est_decode|default|rocket", "est_decode|default|rocket", 1),
              ("PnP + association (Rocket)", "est_measure|default|rocket", "est_measure|default|rocket", 1),
              ("gate filter step x2 (Rocket)", "est_filter_step|default|rocket", "est_filter_step|default|rocket", 2),
              ("MPC x2 (Saturn)", "mpc|admm_it2|saturn", "mpc|admm_it30|saturn", 2),
              ("vision planner / 2 (Gemmini)", "planner|S_r128x96_b8|gemmini", "planner|S_r128x96_b8|gemmini", 0.5)]
    rows = {"mandatory\n(w0.25, 2 iters)": [ms(L[a]) * k for _, a, _, k in stages],
            "full fidelity\n(w1.0, 30 iters)": [ms(L[b]) * k for _, _, b, k in stages]}
    fig, ax = plt.subplots(figsize=(6.6, 1.9))
    for yi, (lab, vals) in enumerate(rows.items()):
        x0 = 0.0
        for si, v in enumerate(vals):
            ax.barh(yi, v, left=x0, color=C[si], height=0.55, edgecolor="white", linewidth=1,
                    label=stages[si][0] if yi == 0 else None)
            if v > 2.2:
                ax.text(x0 + v / 2, yi, f"{v:.1f}", ha="center", va="center", fontsize=6, color="white")
            x0 += v
        ax.text(x0 + 0.4, yi, f"{x0:.1f} ms", va="center", fontsize=6.5, color=INK)
    ax.axvline(frame_ms, color=INK, lw=1, ls="--"); ax.text(frame_ms + 0.4, -0.45, "40 ms frame", fontsize=6, color=INK, ha="left")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(list(rows), fontsize=6.5); ax.invert_yaxis()
    ax.set_xlabel(f"ms per camera frame at {f_mhz:.0f} MHz (one tile: Rocket + Saturn + Gemmini)")
    ax.grid(axis="y", visible=False); ax.set_xlim(0, frame_ms * 1.25)
    ax.legend(fontsize=5.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.45))
    json.dump(dict(f_mhz=f_mhz, stages=[s[0] for s in stages], ms=rows), open(f"{OUT}/fig_breakdown.json", "w"), indent=1)
    save(fig, "fig_breakdown")


if __name__ == "__main__":
    fig_det_cost(); fig_mpc(); fig_soc(); fig_policies(); fig_breakdown()
