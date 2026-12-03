#!/usr/bin/env python3
"""vq-power-budget: board runs -> tables + figures.
  - extracts xfer/r_<arm>.tar, runs the tool's analyze.py per run
  - value per arm from the measured value curves (EXTRAPOLATIONS flagged)
  - results/runs_table.md, results/modes_table.md, results/value_table.md, results/summary.json
  - figs/value_vs_budget.{png,pdf}, figs/mode_power_stacks.{png,pdf}"""
import json, os, subprocess, tarfile
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = "/scratch2/dima/power_budget"
TOOL = f"{W}/XPU-RT/runtime/walker/tools/vq_power_budget"
PLAN = json.load(open(f"{W}/results/scenario_plan.json"))
ARMS = ["asw", "ter_b4.5", "sta_b4.5", "ter_b2.9", "sta_b2.9", "ter_b2.4", "sta_b2.4"]

# ---- value curves -------------------------------------------------------------------------------------------------
# navigation: forest_ground_v2 closed loop (tradeoff_analysis/nav/rungs.md, people off + on, 244 episodes / 63 trails,
# 0.8 m/s, 10 Hz): success with 95 % trail-cluster bootstrap CI
NAV = {("R2", 10): (0.881, 0.821, 0.933, False), ("R3", 10): (0.881, 0.810, 0.940, False),
       ("R5", 10): (0.619, 0.536, 0.698, False),
       ("R5", 5): (0.619, 0.536, 0.698, True)}          # EXTRAPOLATION: 5 Hz unmeasured, R5 10 Hz taken as its upper bound
# vegetation: loco-vision phase E pass 1 (student + support layer, 5 lanes, one seed, success 0 in every arm): mean
# progress x / 42 m; relative to 10 Hz
VEG = {10: 11.52 / 42, 5: 9.50 / 42, 2: 9.48 / 42, 0: 2.94 / 42}
# gap: vq-integ2 board-in-the-loop MPC (C690 rerun): v4m3 split 6 / 6, v4m3 GPU 6 / 6 (rough / rubble / stairs x 2 seeds)
MPC = {"split": 1.0, "GPU": 1.0}


def fid(tab):
    return PLAN["step_power"][tab]["fid"]


def arm_value(a):
    """time-weighted per-phase value: nav success x (V: support progress / 10 Hz progress) x (G: MPC success)"""
    tabs = a["tables"]
    tot = tw = nav_tw = 0.0
    extrap = False
    veg = mpc = None
    for m, t0, t1 in a["phases"]:
        t1 = min(t1, 17.0)
        if t1 <= t0:
            continue
        dt = t1 - t0
        if m == "C":
            ci = a["C"]
            rung, hz = (("R5", 5) if ci["asr_frames"] == "E_s2" else
                        ({"E_w": "R2", "E_s0": "R3", "E_s1": "R5"}[ci["asr_frames"]], 10))
            v = NAV[(rung, hz)]
            nav = v[0]; extrap |= v[3]; val = nav
        else:
            rung, hz, sup, form = fid(tabs[m])
            v = NAV[(rung, hz)]
            nav = v[0]; extrap |= v[3]; val = nav
            if m == "V":
                veg = VEG[sup] / VEG[10]; val *= veg
            if m == "G":
                mpc = MPC[form]; val *= mpc
        tot += val * dt; nav_tw += nav * dt; tw += dt
    return {"value": tot / tw, "nav_tw": nav_tw / tw, "veg_rel": veg, "mpc": mpc, "extrapolated": extrap}


def run_analysis(arm):
    tag = f"r_{arm}"
    tf = f"{W}/xfer/{tag}.tar"
    if not os.path.exists(tf) or os.path.getsize(tf) == 0:
        return None
    xd = f"{W}/xfer/{tag}"
    os.makedirs(xd, exist_ok=True)
    with tarfile.open(tf) as t:
        t.extractall(xd, filter="data")
    rd = f"{xd}/out/run"
    subprocess.run(["python3", f"{TOOL}/analyze.py", rd, tag, f"{W}/tabs/{arm}", arm], check=True, capture_output=True)
    return json.load(open(f"{rd}/{tag}_metrics.json"))


S = {}
for arm in ARMS:
    a = PLAN["arms"][arm]
    m = run_analysis(arm)
    S[arm] = {"plan": a, "value": arm_value(a), "meas": m}
json.dump(S, open(f"{W}/results/summary.json", "w"), indent=1)

LBL = {"asw": "unbudgeted (as written)", "ter": "terrain-aware", "sta": "static"}
# ---- tables ---------------------------------------------------------------------------------------------------------
def fidstr(a):
    if "tables" not in a:
        return "-"
    f = {m: fid(t) for m, t in a["tables"].items()}
    return (f"E {f['E'][0]} {f['E'][1]} Hz; V {f['V'][0]} {f['V'][1]} Hz, support {f['V'][2]} Hz; "
            f"G {f['G'][0]} {f['G'][1]} Hz, MPC {f['G'][3]}; C frames {a['C']['asr_frames']}/{a['C']['parse_frames']}, "
            f"stretch {a['C']['stretch_ms']:g} ms")


L = ["| run | budget W above idle | fidelity | modelled peak (max mode) W | modelled run mean W | measured run mean W (walker POWER) | idle W | command goal planned / measured ms | misses (jobs) | value | nav success (time-weighted) |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for arm in ARMS:
    s = S[arm]; a = s["plan"]; m = s["meas"] or {}
    dur = {}
    for md, t0, t1 in a["phases"]:
        dur[md] = dur.get(md, 0.0) + (t1 - t0)
    T = sum(dur.values())
    pmean = sum(a["P_W"][md] * d for md, d in dur.items()) / T
    s["model_mean_W"] = pmean
    mi = ", ".join(f"{k} {v}" for k, v in (m.get("misses") or {}).items()) or "0"
    jobs = sum((m.get("jobs") or {}).values())
    L.append(f"| {arm} | {a['budget'] if a['budget'] is not None else 'none'} | {fidstr(a)} | {max(a['P_W'].values()):.2f} | {pmean:.2f} | "
             f"{m.get('above_idle_W', float('nan')):.2f} | {m.get('idle_W', float('nan')):.2f} | "
             f"{a['C']['grounding_planned_end_ms']:.0f} / {(m.get('command') or {}).get('goal_ms', float('nan')):.0f} | {mi} ({jobs}) | "
             f"{s['value']['value']:.3f}{' (extrap.)' if s['value']['extrapolated'] else ''} | {s['value']['nav_tw']:.3f} |")
open(f"{W}/results/runs_table.md", "w").write("\n".join(L) + "\n")
M = ["| run | mode | table | modelled W | measured W (time series, phase mean - idle) | phase s | misses |", "|---|---|---|---|---|---|---|"]
for arm in ARMS:
    s = S[arm]; a = s["plan"]; m = s["meas"] or {}
    for ph in m.get("phases", []):
        md = ph["mode"]
        tab = a["tables"][md] if md in "EVG" else f"C ({a['C']['asr_frames']}/{a['C']['parse_frames']}, +{a['C']['stretch_ms']:g} ms)"
        M.append(f"| {arm} | {md} | {tab} | {a['P_W'][md]:.2f} | {ph['P_meas_W'] if ph['P_meas_W'] is not None else '-'} | "
                 f"{ph['t0']:.2f}-{ph['t1']:.2f} | {ph['misses'] or 0} |")
open(f"{W}/results/modes_table.md", "w").write("\n".join(M) + "\n")
print("\n".join(L)); print("\n".join(M))
json.dump(S, open(f"{W}/results/summary.json", "w"), indent=1)

# ---- figures --------------------------------------------------------------------------------------------------------
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
S1, S2 = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.labelcolor": INK, "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.facecolor": SURF})
budgets = [2.4, 2.9, 4.5]
x_asw = max(S["asw"]["plan"]["P_W"].values())
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
for kind, col, mk in (("ter", S1, "o"), ("sta", S2, "s")):
    xs = budgets + [x_asw]
    keys = [f"{kind}_b{b:g}" for b in budgets] + ["asw"]
    vals = [S[k]["value"]["value"] for k in keys]
    nav = [S[k]["value"]["nav_tw"] for k in keys]
    goal = [((S[k]["meas"] or {}).get("command") or {}).get("goal_ms") or S[k]["plan"]["C"]["grounding_planned_end_ms"] for k in keys]
    for ax, ys in ((axs[0], vals), (axs[1], nav), (axs[2], [g / 1e3 for g in goal])):
        ax.plot(xs, ys, color=col, lw=2, marker=mk, ms=8, mec=SURF, mew=2, label=LBL[kind], zorder=3)
        for xx, k, yy in zip(xs, keys, ys):
            if S[k]["value"]["extrapolated"] and ax is not axs[2]:
                ax.plot([xx], [yy], marker=mk, ms=8, mfc=SURF, mec=col, mew=2, zorder=4)
for ax, t in zip(axs, ("task value (nav x support x MPC, time-weighted)", "navigation success, time-weighted",
                       "command latency, EOU detection -> goal (s)")):
    ax.set_title(t, fontsize=9, color=INK, loc="left")
    ax.set_xlabel("per-mode power budget, W above idle")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xticks(budgets + [x_asw]); ax.set_xticklabels([f"{b:g}" for b in budgets] + [f"none\n({x_asw:.1f})"])
axs[0].set_ylim(0, 1); axs[1].set_ylim(0.5, 0.95)
axs[0].legend(frameon=False, loc="lower right")
fig.text(0.01, 0.01, "Open markers: the run includes the R5 5 Hz navigation rung, whose success is EXTRAPOLATED (R5 at 10 Hz taken as an "
         "upper bound).\nSupport value: loco-vision phase E pass 1 (n = 5, one seed); MPC: board-in-the-loop v4m3, 6 / 6 in both forms. "
         "Latency: measured on the board.", fontsize=7, color=MUTED)
fig.tight_layout(rect=(0, 0.07, 1, 1))
for e in ("png", "pdf"):
    fig.savefig(f"{W}/figs/value_vs_budget.{e}", dpi=200)

COMPS = [("student", "#2a78d6"), ("perception", "#eb6834"), ("support net", "#1baf7a"), ("MPC", "#eda100"),
         ("command", "#e87ba4"), ("NPU static", "#008300")]
fig, ax = plt.subplots(figsize=(12, 4.2))
x = 0; ticks = []; labs = []; seen = set()
for arm in ARMS:
    a = S[arm]["plan"]; m = S[arm]["meas"] or {}
    meas = {}
    for ph in m.get("phases", []):
        if ph["P_meas_W"] is not None and (ph["t1"] - ph["t0"]) > 0.4:
            meas.setdefault(ph["mode"], []).append((ph["P_meas_W"], ph["t1"] - ph["t0"]))
    for md in "EVGC":
        if md in "EVG":
            comp = PLAN["step_power"][a["tables"][md]]["comp"]
        else:
            comp = a["C"]["comp"]
        b = 0.0
        for c, col in COMPS:
            h = comp.get(c, 0.0)
            if h > 0:
                ax.bar(x, h, bottom=b, width=0.8, color=col, edgecolor=SURF, linewidth=1.5,
                       label=c if c not in seen else None)
                seen.add(c); b += h
        if md in meas:
            w = sum(d for _, d in meas[md]); pm = sum(p * d for p, d in meas[md]) / w
            ax.plot([x], [pm], marker="D", ms=6, color=INK, mec=SURF, mew=1.5, ls="none",
                    label="measured (phase mean)" if "meas" not in seen else None, zorder=5)
            seen.add("meas")
        ticks.append(x); labs.append(md); x += 1
    if a["budget"] is not None:
        ax.hlines(a["budget"], x - 4.45, x - 0.55, color=MUTED, lw=1.2, ls="--", zorder=4)
    ax.text(x - 2.5, -0.95, arm.replace("ter_b", "terrain ").replace("sta_b", "static ").replace("asw", "unbudgeted"),
            ha="center", fontsize=8, color=INK)
    x += 0.8
ax.set_xticks(ticks); ax.set_xticklabels(labs)
ax.set_ylabel("W above idle (modelled stack)")
ax.set_ylim(-1.2, 7); ax.spines["bottom"].set_position(("data", 0))
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
hs = [Patch(color=c, label=n) for n, c in COMPS] + [Line2D([], [], marker="D", ms=6, color=INK, ls="none", label="measured (phase mean)"),
                                                   Line2D([], [], color=MUTED, ls="--", lw=1.2, label="budget")]
ax.legend(handles=hs, frameon=False, ncol=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
ax.set_title("Per-mode board power above idle: modelled components (bars), measured phase means (diamonds), per-mode budget (dashed)",
             fontsize=9, loc="left")
fig.tight_layout()
for e in ("png", "pdf"):
    fig.savefig(f"{W}/figs/mode_power_stacks.{e}", dpi=200)
print("figs written")
