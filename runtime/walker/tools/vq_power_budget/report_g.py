#!/usr/bin/env python3
"""vq-power-budget, guard band (Q574 option 1, 2026-12-03): plans fit budget - 0.3 W; command energy refit (cev1).
Combines the guard-0 set (results/summary.json, report.py) with the guarded set (results/scenario_plan_g0.3.json):
  - runs that the guard does not change (+4.5 W: same tables) reuse the guard-0 board runs
  - +2.9 W re-run on the board (2 repeats per arm), +2.4 W has no plan (gap mode floor 2.20 W > 2.1 W)
Outputs results/runs_table_g0.3.md, results/modes_table_g0.3.md, results/summary_g0.3.json, figs/value_vs_budget.{png,pdf},
figs/mode_power_stacks.{png,pdf} (guarded set; the guard-0 stacks stay in figs/mode_power_stacks_g0.{png,pdf})."""
import json, os, shutil, subprocess, tarfile
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

W = "/scratch2/dima/power_budget"
TOOL = f"{W}/XPU-RT/runtime/walker/tools/vq_power_budget"
P0 = json.load(open(f"{W}/results/scenario_plan.json"))
PG = json.load(open(f"{W}/results/scenario_plan_g0.3.json"))
S0 = json.load(open(f"{W}/results/summary.json"))
GUARD = PG["guard_W"]
NAV = {("R2", 10): (0.881, False), ("R3", 10): (0.881, False), ("R5", 10): (0.619, False), ("R5", 5): (0.619, True)}
VEG = {10: 11.52 / 42, 5: 9.50 / 42, 2: 9.48 / 42, 0: 2.94 / 42}
MPC = {"split": 1.0, "GPU": 1.0}
# guarded arm -> board runs (tables identical to the guard-0 arm where the guard changes nothing)
RUNS = {"asw": ["r_asw"], "ter_b4.5_g0.3": ["r_ter_b4.5"], "sta_b4.5_g0.3": ["r_sta_b4.5"],
        "ter_b2.9_g0.3": ["r_ter_b2.9_g0.3_a", "r_ter_b2.9_g0.3_b"], "sta_b2.9_g0.3": ["r_sta_b2.9_g0.3_a", "r_sta_b2.9_g0.3_b"]}
SAME = {"ter_b4.5_g0.3": "ter_b4.5", "sta_b4.5_g0.3": "sta_b4.5"}


def fid(plan, tab):
    return plan["step_power"][tab]["fid"]


def arm_value(plan, a):
    tot = tw = nav_tw = 0.0
    extrap = False
    for m, t0, t1 in a["phases"]:
        t1 = min(t1, 17.0)
        if t1 <= t0:
            continue
        dt = t1 - t0
        if m == "C":
            ci = a["C"]
            key = ("R5", 5) if ci["asr_frames"] == "E_s2" else ({"E_w": "R2", "E_s0": "R3", "E_s1": "R5"}[ci["asr_frames"]], 10)
            nav = NAV[key][0]; extrap |= NAV[key][1]; val = nav
        else:
            rung, hz, sup, form = fid(plan, a["tables"][m])
            nav = NAV[(rung, hz)][0]; extrap |= NAV[(rung, hz)][1]; val = nav
            if m == "V":
                val *= VEG[sup] / VEG[10]
            if m == "G":
                val *= MPC[form]
        tot += val * dt; nav_tw += nav * dt; tw += dt
    return {"value": tot / tw, "nav_tw": nav_tw / tw, "extrapolated": extrap}


def analyze(tag, tabdir):
    tf = f"{W}/xfer/{tag}.tar"
    xd = f"{W}/xfer/{tag}"
    if not os.path.exists(f"{xd}/out/run/{tag}.log"):
        os.makedirs(xd, exist_ok=True)
        with tarfile.open(tf) as t:
            t.extractall(xd, filter="data")
    rd = f"{xd}/out/run"
    subprocess.run(["python3", f"{TOOL}/analyze.py", rd, tag, tabdir, tag], check=True, capture_output=True)
    return json.load(open(f"{rd}/{tag}_metrics.json"))


SG = {}
for arm, tags in RUNS.items():
    a = PG["arms"][arm]
    tabdir = f"{W}/tabs/{SAME.get(arm, arm)}"
    ms = [analyze(t, tabdir) for t in tags if os.path.exists(f"{W}/xfer/{t}.tar") and os.path.getsize(f"{W}/xfer/{t}.tar") > 0]
    SG[arm] = {"plan": a, "value": arm_value(PG, a), "meas": ms, "runs": tags}
for arm in ("ter_b2.4_g0.3", "sta_b2.4_g0.3"):
    SG[arm] = {"plan": PG["arms"][arm], "value": None, "meas": [], "runs": [], "infeasible": True}
json.dump(SG, open(f"{W}/results/summary_g0.3.json", "w"), indent=1)


def fidstr(plan, a):
    f = {m: fid(plan, t) for m, t in a["tables"].items()}
    return (f"E {f['E'][0]} {f['E'][1]} Hz; V {f['V'][0]} {f['V'][1]} Hz, support {f['V'][2]} Hz; G {f['G'][0]} {f['G'][1]} Hz, "
            f"MPC {f['G'][3]}; C {a['C']['asr_frames']}/{a['C']['parse_frames']} +{a['C']['stretch_ms']:g} ms")


L = [f"Guard band {GUARD} W (plans fit budget - guard); command energy refit (ASR 1.55 J, 82 mJ NPU wake per gated parser call).",
     "", "| run | budget W | fidelity | modelled peak W | measured run mean W | command goal ms (planned / measured) | max phase overshoot W (measured - budget) | misses | value | nav success (tw) | board runs |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
M = ["| run | board run | mode | table | modelled W | measured W | measured - budget W | phase s | misses |", "|---|---|---|---|---|---|---|---|---|"]
for arm, s in SG.items():
    a = s["plan"]
    if s.get("infeasible"):
        L.append(f"| {arm} | {a['budget']} | no plan: the gap mode's floor (R5 5 Hz + GPU MPC) is 2.20 W > {a['budget'] - GUARD:.2f} W | - | - | - | - | - | - | - | - |")
        continue
    over = []
    for tag, m in zip(s["runs"], s["meas"]):
        for ph in m["phases"]:
            md = ph["mode"]
            if ph["P_meas_W"] is None or ph["t1"] - ph["t0"] < 0.9:
                continue
            ob = ph["P_meas_W"] - a["budget"] if a["budget"] is not None else None
            if ob is not None:
                over.append(ob)
            tab = a["tables"][md] if md in "EVG" else f"C +{a['C']['stretch_ms']:g} ms"
            M.append(f"| {arm} | {tag} | {md} | {tab} | {a['P_W'][md]:.2f} | {ph['P_meas_W']:.2f} | "
                     f"{'%+.2f' % ob if ob is not None else '-'} | {ph['t0']:.2f}-{ph['t1']:.2f} | {ph['misses'] or 0} |")
    rm = " / ".join(f"{m['above_idle_W']:.2f}" for m in s["meas"])
    gm = " / ".join(f"{(m.get('command') or {}).get('goal_ms', float('nan')):.0f}" for m in s["meas"])
    mi = " / ".join((", ".join(f"{k} {v}" for k, v in m["misses"].items()) or "0") for m in s["meas"])
    L.append(f"| {arm} | {a['budget'] if a['budget'] is not None else 'none'} | {fidstr(PG, a)} | {max(a['P_W'].values()):.2f} | {rm} | "
             f"{a['C']['grounding_planned_end_ms']:.0f} / {gm} | {('%+.2f' % max(over)) if over else '-'} | {mi} | "
             f"{s['value']['value']:.3f}{' (extrap.)' if s['value']['extrapolated'] else ''} | {s['value']['nav_tw']:.3f} | {', '.join(s['runs'])} |")
open(f"{W}/results/runs_table_g0.3.md", "w").write("\n".join(L) + "\n")
open(f"{W}/results/modes_table_g0.3.md", "w").write("\n".join(M) + "\n")
print("\n".join(L)); print("\n".join(M))

# ---- figures ---------------------------------------------------------------------------------------------------------
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
S1, S2 = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.labelcolor": INK, "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.facecolor": SURF})
if os.path.exists(f"{W}/figs/mode_power_stacks.png") and not os.path.exists(f"{W}/figs/mode_power_stacks_g0.png"):
    for e in ("png", "pdf"):
        shutil.copy(f"{W}/figs/mode_power_stacks.{e}", f"{W}/figs/mode_power_stacks_g0.{e}")
budgets = [2.4, 2.9, 4.5]
x_asw = max(S0["asw"]["plan"]["P_W"].values())
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
for kind, col, mk in (("ter", S1, "o"), ("sta", S2, "s")):
    # guard 0 (first board set): thin dashed
    k0 = [f"{kind}_b{b:g}" for b in budgets] + ["asw"]
    xs0 = budgets + [x_asw]
    v0 = [S0[k]["value"]["value"] for k in k0]
    n0 = [S0[k]["value"]["nav_tw"] for k in k0]
    g0 = [((S0[k]["meas"] or {}).get("command") or {}).get("goal_ms", 0) / 1e3 for k in k0]
    for ax, ys in zip(axs, (v0, n0, g0)):
        ax.plot(xs0, ys, color=col, lw=1.2, ls="--", alpha=0.55, marker=mk, ms=5, label=f"{'terrain-aware' if kind == 'ter' else 'static'}, guard 0")
    # guard 0.3: solid, measured (mean of repeats)
    kg = [f"{kind}_b{b:g}_g0.3" for b in budgets[1:]] + ["asw"]
    xsg = budgets[1:] + [x_asw]
    vg = [SG[k]["value"]["value"] for k in kg]
    ng = [SG[k]["value"]["nav_tw"] for k in kg]
    gg = [sum((m.get("command") or {}).get("goal_ms", 0) for m in SG[k]["meas"]) / len(SG[k]["meas"]) / 1e3 for k in kg]
    for ax, ys in zip(axs, (vg, ng, gg)):
        ax.plot(xsg, ys, color=col, lw=2, marker=mk, ms=8, mec=SURF, mew=2, label=f"{'terrain-aware' if kind == 'ter' else 'static'}, guard 0.3 W", zorder=3)
    for ax in axs[:2]:
        ax.plot([2.4], [0.02 if ax is axs[0] else 0.505], marker="x", ms=8, color=col, mew=2, ls="none", zorder=4)
for ax, t in zip(axs, ("task value (nav x support x MPC, time-weighted)", "navigation success, time-weighted",
                       "command latency, EOU detection -> goal (s)")):
    ax.set_title(t, fontsize=9, color=INK, loc="left")
    ax.set_xlabel("per-mode power budget, W above idle")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xticks(budgets + [x_asw]); ax.set_xticklabels([f"{b:g}" for b in budgets] + [f"none\n({x_asw:.1f})"])
axs[0].set_ylim(0, 1); axs[1].set_ylim(0.5, 0.95)
axs[0].legend(frameon=False, loc="lower right", fontsize=7)
fig.text(0.01, 0.01, "x at 2.4 W: no plan with the 0.3 W guard (the gap mode's floor is 2.20 W). The R5 5 Hz navigation rung's success is "
         "EXTRAPOLATED (R5 at 10 Hz as an upper bound).\nSupport value: loco-vision phase E pass 1 (n = 5, one seed); MPC: board-in-the-loop "
         "v4m3, 6 / 6 both forms. Latency measured on the board (guard 0.3: mean of 2 runs at 2.9 W).", fontsize=7, color=MUTED)
fig.tight_layout(rect=(0, 0.08, 1, 1))
for e in ("png", "pdf"):
    fig.savefig(f"{W}/figs/value_vs_budget.{e}", dpi=200)

COMPS = [("student", "#2a78d6"), ("perception", "#eb6834"), ("support net", "#1baf7a"), ("MPC", "#eda100"),
         ("command", "#e87ba4"), ("NPU static", "#008300")]
fig, ax = plt.subplots(figsize=(10, 4.2))
x = 0; ticks = []; labs = []
order = ["asw", "ter_b4.5_g0.3", "sta_b4.5_g0.3", "ter_b2.9_g0.3", "sta_b2.9_g0.3"]
for arm in order:
    a = SG[arm]["plan"]
    meas = {}
    for m in SG[arm]["meas"]:
        for ph in m["phases"]:
            if ph["P_meas_W"] is not None and (ph["t1"] - ph["t0"]) > 0.9:
                meas.setdefault(ph["mode"], []).append(ph["P_meas_W"])
    for md in "EVGC":
        comp = PG["step_power"][a["tables"][md]]["comp"] if md in "EVG" else a["C"]["comp"]
        b = 0.0
        for c, col in COMPS:
            h = comp.get(c, 0.0)
            if h > 0:
                ax.bar(x, h, bottom=b, width=0.8, color=col, edgecolor=SURF, linewidth=1.5)
                b += h
        for pm in meas.get(md, []):
            ax.plot([x], [pm], marker="D", ms=5, color=INK, mec=SURF, mew=1.2, ls="none", zorder=5)
        ticks.append(x); labs.append(md); x += 1
    if a["budget"] is not None:
        ax.hlines(a["budget"], x - 4.45, x - 0.55, color=MUTED, lw=1.2, ls="--", zorder=4)
        ax.hlines(a["budget"] - GUARD, x - 4.45, x - 0.55, color=MUTED, lw=0.8, ls=":", zorder=4)
    ax.text(x - 2.5, -0.95, arm.replace("_g0.3", "").replace("ter_b", "terrain ").replace("sta_b", "static ").replace("asw", "unbudgeted"),
            ha="center", fontsize=8, color=INK)
    x += 0.8
ax.set_xticks(ticks); ax.set_xticklabels(labs)
ax.set_ylabel("W above idle")
ax.set_ylim(-1.2, 6.6); ax.spines["bottom"].set_position(("data", 0))
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
hs = [Patch(color=c, label=n) for n, c in COMPS] + [Line2D([], [], marker="D", ms=5, color=INK, ls="none", label="measured (phase mean, per run)"),
                                                   Line2D([], [], color=MUTED, ls="--", lw=1.2, label="budget"),
                                                   Line2D([], [], color=MUTED, ls=":", lw=0.8, label="budget - 0.3 W guard")]
ax.legend(handles=hs, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
ax.set_title("Per-mode board power with the 0.3 W guard: modelled components (bars, command refit), measured phase means (diamonds)",
             fontsize=9, loc="left")
fig.tight_layout()
for e in ("png", "pdf"):
    fig.savefig(f"{W}/figs/mode_power_stacks.{e}", dpi=200)
print("figs written")
