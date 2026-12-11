"""Board power model of XPU-RT plans and the power-budget constraint (VENTUNO Q, 2026-12-02; Dima's approval of the same
date: "synthesise schedules / fidelities under a board power budget, like the utilisation cap but in watts").

Power model (board input power above idle, W, averaged over the plan's hyperperiod H):

    P = sum over jobs j of E_j * r_j  +  sum over device kinds d used by the plan of S_d

  E_j  energy per job above idle (mJ), by network identifier (energy_mJ). A network without an entry falls back to
       active_W[kind] x its modelled busy time on that kind (dispatch durations of the solved schedule; before the solve,
       the cheapest single-kind profile time), i.e. a per-device active power.
  r_j  jobs per second (num_instances / H).
  S_d  static power of a device kind that the plan uses at all (static_W): the burst-clock / keep-warm residency the
       per-job energies (measured back to back by `htp run` / the benches) do not include.
P_idle (the board with every model loaded and its accelerator votes held, no work) is not part of P: the walker measures
it before every run (--power 1) and it drifts between runs (6.9-7.5 W on the VENTUNO Q), so budgets are given ABOVE IDLE.

Budget: hardware.power_budget in the spec (W above idle; false / absent = none) or the scheduler CLI --power-budget W
(off | W). Plans are fitted to budget - guard: the guard band (hardware.power_guard or --power-guard W, default
DEFAULT_GUARD_W = 0.3 W, Dima's Q574 call) absorbs the model and idle-drift error; 0 fits the budget itself. Off by default for every target: without a budget the scheduler output is byte-identical to before. With a
budget a plan is accepted only if its modelled P is at or below the budget (and, where the utilisation cap is on,
within the cap); otherwise the spec's scheduler.fidelity_ladder is walked as for the cap (util_cap.py) and the first
step within both is the plan. The budget is per plan, i.e. per mode table: it bounds the mode's mean power over its
hyperperiod (a per-mode peak); an average over a mission is the caller's (mode sequence) business.

Profiled energies (power-pareto, 2026-12-03): hardware.power_profile = {network identifier: {device-set key: {machines:
{"energy_mJ": E, "static_W": S, ...}}}} (keys as placement_key: "htp" 1, "gpu" 1, "cpu_p" 1/2/4, "cpu_e" 1/2, "cpu_p+gpu" 5),
measured per node x placement by the energy-profiling harness (interleaved ON / OFF blocks, rate sweep: E = energy per
job, S = the device set's in-use static power, reached at device duty static_duty0 and ramping linearly below it) and carried into the spec by xw_vq_devices.py from a
PROFILE "_energy" block. When present, schedule_power charges each job the profiled energy of its placement and each
device set the largest profiled static of the networks on it; networks without a profiled entry fall back to the fitted
model below. hardware.power_source = "fitted" ignores the profile. Without a profile nothing changes.

Model parameters: DEFAULT_MODELS[target] (VENTUNO Q fit below); a spec overrides with hardware.power_model
({"energy_mJ": {...}, "active_W": {...}, "static_W": {...}}, partial maps merge with the defaults).
"""
from __future__ import annotations

import copy

# VENTUNO Q (QCS8275) power model, fitted 2026-12-02 (/scratch2/dima/power_budget, code/fit_model.py; see MODEL_NOTES).
# Per-job energies are board INA232 measurements above idle at burst (vq-light-percep `htp run`, loco-vision, vq-stairs-port)
# except where the note says FITTED; fitted terms are least squares on the walker runs of hard-smoke, xpurt-cap-shed and
# the power-budget calibration runs (one mode table alone each). Keys are network identifiers of the vq-rt-gantt /
# vq-power-budget workloads.
DEFAULT_MODELS = {
    "qcs8275": {
        "energy_mJ": {
            "stu": 5.1,        # DiffuseLoco ft3 2-pass student (vq-stairs-port), NPU
            "da2": 163.78,     # Depth Anything V2 252x448 (vq-light-percep htp run, burst, above idle), NPU
            "da2m": 105.81,    # Depth Anything V2 210x378 (R3 depth)
            "da2s": 54.51,     # Depth Anything V2 154x266 (R5 depth)
            "clips": 61.32,    # CLIPSeg@160 p4
            "clip": 278.85,    # CLIPSeg@352 p5 (R0 segmentation)
            "sup": 70.0,       # support-surface net, DINOv2-S 224x308 (loco-vision sups)
            "supb": 228.0,     # support-surface net, DINOv2-B (loco-vision supb)
            "vipl": 46.6,      # ViPlanner p13k W8A8: FITTED (no standalone measurement)
            "mpc": 37.0,       # sampling MPC v4m3, CPU + GPU split form, per plan: FITTED (one config, vq-power-budget c_G_w)
            "mpcg": 18.6,      # sampling MPC v4m3, GPU form, per plan: FITTED (one config, c_G_s0)
            "asr": 1550.0,     # whisper tiny.en on the A78C x4, per command: FITTED on 18 single command events (cev1,
                               # 2026-12-03; se 0.16 J); the back-to-back calibration (c_LA) had given 2.04 J
            "q0": 86.3,        # Qwen2.5-1.5B parser group plan g0, per group: FITTED (c_LR; cev1 scale 1.02 +- 0.08)
            "qh": 62.2,        # parser head: q0 x its in-walker time ratio 11.745 / 16.287
            "map": 0.0,        # elevation map 10 Hz + Silero VAD 40 Hz on the A55s: fitted -0.135 W together, below
            "vad": 0.0,        # the sensor resolution: held at 0
        },
        "active_W": {"htp": 7.5, "gpu": 2.0, "cpu_p": 1.0, "cpu_e": 0.2},   # fallback only (networks without an energy)
        "static_W": {"htp": 0.206},                                          # NPU in use: FITTED
    },
}
# NPU wake-up energy of an NPU job gated after an idle gap (a stretched parser call): 82 mJ (cev1, se 44 mJ); used by the
# command composites (runtime/walker/tools/vq_power_budget), not by solved plans
WAKE_MJ = {"qcs8275": {"htp": 82.0}}
MODEL_NOTES = {"qcs8275": "vq-power-budget fit 2026-12-02 (/scratch2/dima/power_budget/results/power_model_fit.md): 23 board "
                          "configs (hard-smoke, xpurt-cap-shed, 11 calibration runs), 6 parameters, rms 0.10 W, max 0.20 W, "
                          "leave-one-out max 0.25 W; MPC / parser energies each set by one config, ASR refit on 18 single events (2026-12-03); active_W "
                          "fallbacks are UNVERIFIED guesses"}
EPS = 1e-9
# Guard band (Dima, Q574 option 1, 2026-12-03): plans are fitted to budget - guard. The default covers the measured model
# + idle error of the first board validation (4 command phases 0.16-0.31 W over a budget planned exactly to it).
DEFAULT_GUARD_W = 0.3


def machine_kind(m: str) -> str:
    return m.split("#", 1)[0].strip().lower()


def parse_cli(s):
    """--power-budget value: None (not given), False ('off'), or W above idle (float)"""
    if s is None:
        return None
    s = str(s).strip()
    if s.lower() in ("off", "none", "false"):
        return False
    return float(s)


def resolve_budget(spec: dict, cli=None):
    """budget in W above idle in force for this spec, or None (no budget). cli: parse_cli() result."""
    if cli is False:
        return None
    if isinstance(cli, (int, float)) and not isinstance(cli, bool):
        return float(cli)
    b = (spec.get("hardware") or {}).get("power_budget", None)
    if b is None or b is False:
        return None
    if isinstance(b, dict):
        b = b.get("above_idle_W")
        return None if b is None else float(b)
    return float(b)


def parse_guard_cli(s):
    """--power-guard value: None (not given) or W (0 = plan to the budget itself)"""
    if s is None:
        return None
    return float(s)


def resolve_guard(spec: dict, cli=None) -> float:
    """guard band in W subtracted from the budget: CLI, else hardware.power_guard, else DEFAULT_GUARD_W"""
    if cli is not None:
        return float(cli)
    g = (spec.get("hardware") or {}).get("power_guard", None)
    return DEFAULT_GUARD_W if g is None else float(g)


def resolve_model(spec: dict) -> dict:
    hw = spec.get("hardware") or {}
    target = ((hw.get("profile") or {}).get("target") or "").lower()
    m = copy.deepcopy(DEFAULT_MODELS.get(target) or {"energy_mJ": {}, "active_W": {}, "static_W": {}})
    for k, v in (hw.get("power_model") or {}).items():
        if isinstance(v, dict):
            m.setdefault(k, {}).update(v)
        else:
            m[k] = v
    return m


def _net_ident(name, net):
    return net.get("identifier", name)


def placement_key(hardware_target: str):
    """(device-set key, machines) of a dispatch target: "HTP#0" -> ("htp", 1), "CPU_P#0+CPU_P#1" -> ("cpu_p", 2),
    the split group "GPU#0+CPU_P#0+..+CPU_P#3" -> ("cpu_p+gpu", 5): the key of hardware.power_profile entries"""
    ms = [m.strip() for m in str(hardware_target).split("+")]
    return "+".join(sorted({machine_kind(m) for m in ms})), len(ms)


def resolve_profile(spec: dict):
    """profiled per-node energies (hardware.power_profile, written by the energy-profiling harness through
    xw_vq_devices.py spec) or None. hardware.power_source = "fitted" ignores them."""
    hw = spec.get("hardware") or {}
    if str(hw.get("power_source", "profiled")).lower() == "fitted":
        return None
    return hw.get("power_profile") or None


def _profile_entry(prof, ident, key, width):
    e = (prof or {}).get(ident, {}).get(key, {})
    return e.get(str(width))


def _schedule_power_profiled(spec, rows, model, prof, names):
    """schedule_power with profiled energies: per job (network instance) its placement (the device set of its
    longest-running dispatch) and the profiled energy there, else the fitted / fallback model; static power per device
    set = the largest profiled in-use static (clipped at 0) of the networks placed on it, the fitted static_W for
    device kinds no profiled set covers."""
    H = float(spec["hyperperiod_ms"])
    E, act, stat = model.get("energy_mJ", {}), model.get("active_W", {}), model.get("static_W", {})
    nets = spec["networks"]
    jobs = {}
    kinds = set()
    busy_set = {}
    for v in rows:
        _k = placement_key(v["hardware_target"])[0]
        busy_set[_k] = busy_set.get(_k, 0.0) + float(v["duration"])
        tg = [machine_kind(m) for m in str(v["hardware_target"]).split("+")]
        kinds.update(tg)
        jn = str(v.get("job_name", ""))
        net = next((n for n in names if jn == n or (jn.startswith(n) and jn[len(n):].isdigit())), None)
        if net is None:
            continue
        J = jobs.setdefault((net, jn), {"busy": {}, "kind_ms": {}})
        key = placement_key(v["hardware_target"])
        J["busy"][key] = J["busy"].get(key, 0.0) + float(v["duration"])
        for k in tg:
            J["kind_ms"][k] = J["kind_ms"].get(k, 0.0) + float(v["duration"])
    jobs_W, fallback, src, setstat = {}, [], {}, {}
    for n, net in nets.items():
        ident = _net_ident(n, net)
        inst = int(net.get("num_instances") or 1)
        mine = [J for (nn, _), J in jobs.items() if nn == n]
        w, used = 0.0, set()
        for J in mine:
            key, width = max(J["busy"], key=J["busy"].get)
            pe = _profile_entry(prof, ident, key, width)
            if pe is not None:
                w += float(pe["energy_mJ"]) / H
                used.add(f"profiled {key} x{width}")
                setstat.setdefault(key, []).append((max(0.0, float(pe.get("static_W", 0.0))), float(pe.get("static_duty0", 0.0))))
            elif ident in E:
                w += float(E[ident]) / H
                used.add("fitted")
            else:
                w += sum(act.get(k, 0.0) * ms for k, ms in J["kind_ms"].items()) / H
                used.add("active_W")
        if not mine:                                        # no dispatch (should not happen): the fitted energy
            w = inst * float(E.get(ident, 0.0)) / H
            used.add("fitted")
        if "active_W" in used:
            fallback.append(n)
        jobs_W[n], src[n] = w, sorted(used)
    covered = {k for key in setstat for k in key.split("+")}
    # in-use static of a device set: S x min(1, u / duty0) with u = the set's busy fraction of H (the harness fit: the
    # static ramps with the device duty and saturates at duty0; duty0 0 = constant), the largest over its networks
    static = {}
    for key, cand in sorted(setstat.items()):
        u = busy_set.get(key, 0.0) / H
        v = max(S_ * (min(1.0, u / d0) if d0 > 0 else 1.0) for S_, d0 in cand)
        if v:
            static[key] = round(v, 6)
    static.update({k: float(stat.get(k, 0.0)) for k in sorted(kinds - covered) if stat.get(k, 0.0)})
    P = sum(jobs_W.values()) + sum(static.values())
    return {"P_W": round(P, 4), "jobs_W": {k: round(v, 4) for k, v in jobs_W.items()},
            "static_W": static, "fallback": fallback, "source": "profiled", "energy_source": src}


def schedule_power(spec: dict, dispatches, model: dict | None = None) -> dict:
    """modelled power above idle (W) of a solved schedule: per-network energy x instances / H for networks with an
    energy, active_W x dispatch time for the rest, plus the static term of every device kind with a dispatch.
    With profiled energies (hardware.power_profile, energy-profiling harness) the per-placement values are used
    (_schedule_power_profiled); without them this is unchanged.
    Returns {"P_W", "jobs_W": {network: W}, "static_W": {kind: W}, "fallback": [networks timed by active_W]}."""
    model = model or resolve_model(spec)
    prof = resolve_profile(spec)
    if prof:
        rows = list(dispatches.values()) if isinstance(dispatches, dict) else list(dispatches)
        return _schedule_power_profiled(spec, rows, model, prof, sorted(spec["networks"], key=len, reverse=True))
    H = float(spec["hyperperiod_ms"])
    E, act, stat = model.get("energy_mJ", {}), model.get("active_W", {}), model.get("static_W", {})
    nets = spec["networks"]
    rows = list(dispatches.values()) if isinstance(dispatches, dict) else list(dispatches)
    names = sorted(nets, key=len, reverse=True)
    kinds, busy_by_net = set(), {}
    for v in rows:
        tg = [machine_kind(m) for m in str(v["hardware_target"]).split("+")]
        kinds.update(tg)
        jn = str(v.get("job_name", ""))
        net = next((n for n in names if jn == n or (jn.startswith(n) and jn[len(n):].isdigit())), None)
        if net is None:
            continue
        for k in tg:
            busy_by_net.setdefault(net, {}).setdefault(k, 0.0)
            busy_by_net[net][k] += float(v["duration"])
    jobs_W, fallback = {}, []
    for n, net in nets.items():
        ident = _net_ident(n, net)
        inst = int(net.get("num_instances") or 1)
        if ident in E:
            jobs_W[n] = inst * float(E[ident]) / H        # mJ / ms = W
        else:
            fallback.append(n)
            jobs_W[n] = sum(act.get(k, 0.0) * ms for k, ms in busy_by_net.get(n, {}).items()) / H
    static = {k: float(stat.get(k, 0.0)) for k in sorted(kinds) if stat.get(k, 0.0)}
    P = sum(jobs_W.values()) + sum(static.values())
    return {"P_W": round(P, 4), "jobs_W": {k: round(v, 4) for k, v in jobs_W.items()},
            "static_W": static, "fallback": fallback}


def spec_power(spec: dict, model: dict | None = None):
    """the model's P before solving, or None when a network has no per-job energy (its power depends on the placement).
    Per-job energies are placement-free, so for such specs this is exactly the solved schedule's P less the static
    terms of kinds the solve might leave unused: a pre-screen that never rejects a step the solve would accept as long
    as static_W is taken over the kinds the spec's networks can run on only."""
    model = model or resolve_model(spec)
    H = float(spec["hyperperiod_ms"])
    E = model.get("energy_mJ", {})
    prof = resolve_profile(spec)
    tot = 0.0
    for n, net in spec["networks"].items():
        ident = _net_ident(n, net)
        cand = [float(E[ident])] if ident in E else []
        if prof:                                            # profiled: the cheapest placement (still a lower bound)
            cand += [float(e["energy_mJ"]) for byw in (prof.get(ident) or {}).values() for e in byw.values()]
        if not cand:
            return None
        tot += int(net.get("num_instances") or 1) * min(cand) / H
    return round(tot, 4)


# Same-quality re-placement before fidelity loss (Dima, 2026-12-03, power-pareto): with a budget, the walk tries the
# fidelity ladder's same-fidelity steps (placement-only steps marked "same_fidelity": true, e.g. the MPC on the GPU)
# before any step that lowers fidelity, and with a profiled model it re-solves each over-budget step with the profiled
# mean-power constraint (CP-SAT picks placements) before moving down the ladder. Default: on with the fitted model
# (power_source fitted / no profile); with the profiled model only once that model validates within the fitted model's
# error (PROFILED_REPLACE_DEFAULT). --power-replace on|off or hardware.power_replace override. No budget: no effect.
PROFILED_REPLACE_DEFAULT = False


def parse_replace_cli(s):
    """--power-replace value: None (not given), True (on), False (off)"""
    if s is None:
        return None
    return str(s).strip().lower() in ("on", "1", "true", "yes")


def resolve_replace(spec: dict, cli=None) -> bool:
    if cli is not None:
        return bool(cli)
    v = (spec.get("hardware") or {}).get("power_replace", None)
    if v is not None:
        return bool(v)
    return PROFILED_REPLACE_DEFAULT if resolve_profile(spec) else True


def walk_order(steps, replace: bool):
    """the ladder steps in budget-walk order: same-fidelity steps first when re-placement is on, else as given"""
    if not replace:
        return list(steps)
    return [s for s in steps if s.get("same_fidelity")] + [s for s in steps if not s.get("same_fidelity")]


def over_budget(P: float, budget: float) -> bool:
    return P > budget + EPS


def record(budget, model, power, status, tried, note=None, guard=0.0):
    """the power-budget record written into the cap / budget sidecar (key "power_budget"); plans fit budget - guard"""
    return {"budget_above_idle_W": budget, "guard_W": guard, "limit_W": round(budget - guard, 6), "model": model,
            "model_note": note or "", "power": power, "status": status, "tried": tried}
