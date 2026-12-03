#!/usr/bin/env python3
"""power-pareto figures (matplotlib; reference palette slots 1-3 for series, ink tokens for text):
  figs/pareto_modes.{png,pdf}   same-fidelity placement fronts: gap (G) and overlap (X) at R3 25 Hz: power above idle vs
                                MPC response, per MPC placement; trail (E): map / VAD placements and the NPU DCVS point
                                vs navigation latency. Predicted (fitted C773 model, filled; profiled per-node model with
                                shared static, open square) and board-measured (ring, phase mean power, p50 response)
  figs/pareto_command.{png,pdf} voice command on the trail table: goal latency vs command-table power per ASR form and
                                parser spreading, planned vs measured
  figs/joint.{png,pdf}          fidelity x placement x power for G and X: ladder position (0 = the 2.0 m/s request) vs
                                power (fitted model) per MPC placement, the best entry a budget allows with the ladder
                                only vs with re-placement first
  pp_figs.py"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/scratch2/dima/power_pareto/XPU-RT/runtime/walker/tools/case_tables")
import pp_power as PP
import gen_plan_case as GP

W = "/scratch2/dima/power_pareto"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.titlecolor": INK})
FC = {"S": C1, "G": C2, "B4": C3}
FN = {"S": "MPC split (GPU + A78C x4)", "G": "MPC on the GPU", "B4": "MPC on the A78C x4"}


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    for e in ("png", "pdf"):
        fig.savefig(f"{W}/figs/{name}.{e}", dpi=200)
    plt.close(fig)


def fig_modes(fixed, board):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, m, cfg in ((axs[0], "G", "G_R3_25_0"), (axs[1], "X", "X_R3_25_5")):
        for f in ("S", "G", "B4"):
            R = [r for r in fixed if r.get("plans") and r["cfg"] == cfg and r["placement"].get("mpc") == f
                 and r["placement"].get("map") == "L" and r["placement"].get("vad") == "L"]
            for r in R:
                ps = PP.table_power(f"{W}/solve/{r['tag']}/cpsat.table", "case", "chosen", agg="max")
                ax.scatter(ps, r["mpc_ms"], marker="s", s=34, facecolor="none", edgecolor=FC[f], linewidth=1.4, zorder=3)
                if r.get("P_fitted_W") is not None:
                    ax.scatter(r["P_fitted_W"], r["mpc_ms"], s=34, color=FC[f], edgecolor="white", linewidth=1, zorder=3)
        for b in board:
            if b["mode"] == m and b["mpc"] and "peak" not in b["fidelity"] and "25" in b["fidelity"]:
                ax.scatter(b["P_meas_W"], b["lat_meas_ms"], s=90, facecolor="none", edgecolor=FC[b["mpc"]], linewidth=2.2, zorder=4)
        ax.set_title({"G": "gap + MPC (G), R3 25 Hz", "X": "overlap (X), R3 25 Hz + support 5 Hz"}[m], fontsize=9)
        ax.set_xlabel("board power above idle (W)")
        ax.set_ylabel("MPC response (ms)")
    ax = axs[2]
    for b in board:
        if b["mode"] == "E" and b["fidelity"].startswith("R3 25") and b["run"] in ("b_X_r1", "b_D_dcvs0"):
            col = C2 if "DCVS" in b["dvfs"] else (C3 if "map GPU" in b["fidelity"] else C1)
            ax.scatter(b["P_meas_W"], b["nav_meas_ms"], s=90, facecolor="none", edgecolor=col, linewidth=2.2, zorder=4)
            lab = "NPU DCVS default (half the frames shed)" if "DCVS" in b["dvfs"] else ("map GPU, VAD A78C" if "map GPU" in b["fidelity"] else "default placement")
            off = {"default placement": (-70, 12), "map GPU, VAD A78C": (-80, 26)}.get(lab, (8, -3))
            ax.annotate(lab, (b["P_meas_W"], b["nav_meas_ms"]), xytext=off, textcoords="offset points", fontsize=7, color=INK2)
    ax.set_title("trail (E), R3 25 Hz: placement and NPU clock", fontsize=9)
    ax.set_xlim(1.5, 6.8)
    ax.set_xlabel("board power above idle (W)")
    ax.set_ylabel("navigation latency p50 (ms)")
    hs = [plt.Line2D([], [], marker="o", ls="", color=FC[k], label=FN[k]) for k in ("S", "G", "B4")]
    hs += [plt.Line2D([], [], marker="o", ls="", color=INK2, label="predicted, fitted C773 model"),
           plt.Line2D([], [], marker="s", ls="", mfc="none", mec=INK2, label="predicted, profiled per-node model (shared static)"),
           plt.Line2D([], [], marker="o", ls="", mfc="none", mec=INK2, mew=2, ms=9, label="board-measured")]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, "pareto_modes")


def fig_cmd(cmd, board):
    fig, ax = plt.subplots(1, 1, figsize=(7.8, 4.4))
    rows = [r for r in cmd["rows"] if r.get("feasible")]
    for f in sorted({r["form"] for r in rows}, key=lambda f: (f.startswith("asrc"), f)):
        R = sorted([r for r in rows if r["form"] == f], key=lambda r: -r["cap"])
        col = C1 if f.startswith("asrn") else C2
        ys = [PP.table_power(r["table"], "case", "chosen", agg="max") for r in R]
        ax.plot([r["goal_ms"] / 1e3 for r in R], ys, color=col, lw=1, marker="o", ms=4, mec="white", alpha=0.9)
        ax.annotate(f.replace("asrn_", "npu ").replace("asrc_", "cpu "), (R[0]["goal_ms"] / 1e3, ys[0]), fontsize=7, color=INK2,
                    xytext=(3, 4), textcoords="offset points")
    for b in board:
        if b["goal_meas_s"] is None:
            continue
        col = C1 if b["form"].startswith("asrn") else C2
        ax.scatter(b["goal_meas_s"], b["P_meas_W"], s=90, facecolor="none", edgecolor=col, linewidth=2.2, zorder=4)
        ax.annotate(b["key"], (b["goal_meas_s"], b["P_meas_W"]), xytext=(5, -9), textcoords="offset points", fontsize=7, color=MUTED)
    ax.set_xlabel("command goal latency, end of utterance -> grounding (s)")
    ax.set_ylabel("command-table power above idle (W)")
    hs = [plt.Line2D([], [], color=C1, marker="o", label="NPU-encoder ASR (planned)"),
          plt.Line2D([], [], color=C2, marker="o", label="whisper.cpp on the A78C (planned)"),
          plt.Line2D([], [], marker="o", ls="", mfc="none", mec=INK2, mew=2, ms=9, label="board-measured")]
    ax.legend(handles=hs, loc="upper right", fontsize=7)
    ax.set_title("voice command on the trail table (R2 15 Hz); along a line: parser NPU cap 0.91 -> 0.75 (spread)", fontsize=8)
    fig.tight_layout()
    save(fig, "pareto_command")


def fig_joint(joint, summ):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, m in zip(axs, "GX"):
        R = [r for r in joint if r.get("plans") and r["cfg"].startswith(m + "_") and r.get("P_fitted_W") is not None]
        lad = [GP.cfg(m, e) for e in GP.ladder(GP.request(2.0, m))]
        for f in ("S", "G"):
            pts = sorted((lad.index(r["cfg"]), r["P_fitted_W"]) for r in R if r["placement"].get("mpc") == f and r["cfg"] in lad)
            ax.scatter([p[1] for p in pts], [p[0] for p in pts], s=22, color=FC[f], edgecolor="white", linewidth=0.8, zorder=3)
        S = [s for s in summ if s["mode"] == m]
        bs = [s["budget_W"] for s in S]
        ax.step(bs, [s["ladder"] if s["ladder"] is not None else float("nan") for s in S], where="post", color=INK2, lw=1.2,
                label="best entry within budget: ladder only (MPC split)")
        ax.step(bs, [s["both"] if s["both"] is not None else float("nan") for s in S], where="post", color=C3, lw=1.8,
                label="best entry within budget: re-place first")
        ax.invert_yaxis()
        ax.set_xlabel("power above idle (W, fitted C773 model)")
        ax.set_ylabel("ladder position (0 = request at 2.0 m/s)")
        ax.set_title({"G": "gap + MPC (G)", "X": "overlap (X)"}[m] + "; MPC on the GPU costs +7 ms MPC response", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
    hs = [plt.Line2D([], [], marker="o", ls="", color=FC[k], label=FN[k]) for k in ("S", "G")]
    fig.legend(handles=hs, loc="lower center", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "joint")


if __name__ == "__main__":
    board = load(f"{W}/results/board_points.json") or {"modes": [], "cmd": []}
    fig_modes(load(f"{W}/results/pareto_fixed.json"), board["modes"])
    fig_cmd(load(f"{W}/results/cmd_E_R2_15_0.json"), board["cmd"])
    fig_joint(load(f"{W}/results/pareto_joint.json"), load(f"{W}/results/joint_summary.json"))
    print("ok")
