"""Per-device utilisation cap of XPU-RT plans, and the fidelity ladder a plan degrades along (Q566, 2026-12-02).

Why: on the VENTUNO Q (QCS8275) a static table planned with 1.7 % slack on the NPU (modelled U 0.96) collapses on the
board: lateness cascades across hyperperiods (hard-smoke Smoke 1: 481/580 student and 154/174 navigation misses). The
board's NPU busy saturates at about 0.92, and where the model leaves >= 2.8 % slack it matches the board within 0.5 ms.
So a plan is accepted only if every device's modelled utilisation (busy time per hyperperiod / hyperperiod, per machine)
is at or below its cap; otherwise the plan degrades fidelity along the workload's ladder, or is reported infeasible.
Run-time shedding in the walker (default on for --platform vq) covers what the model misses.

Caps (fractions of the hyperperiod, per machine of a kind):
  htp   0.91   hard-smoke Smoke 1 board data (NPU busy saturates at ~0.92; model within 0.5 ms at >= 2.8 % slack)
  gpu   0.91   no saturation data on the Adreno 623 yet: the NPU value
  cpu_p 0.91   no saturation data on the A78C yet: the NPU value
  cpu_e 0.91   no saturation data on the A55 yet: the NPU value
The cap is off by default for every target, whose schedules are then unchanged (CAP_TARGETS lists targets that turn it
on by default; empty here: origin/main behaviour; the VENTUNO studies set it on with hardware.util_cap or --util-cap
0.91, or CAP_TARGETS = ("qcs8275",) restores the studies' default). A spec overrides with hardware.util_cap ({kind: cap},
partial maps merge with the defaults; false = off); the scheduler CLI overrides both (--util-cap off | 0.9 |
htp=0.9,gpu=0.85).

Fidelity ladder (spec scheduler.fidelity_ladder): the mode's allowed degradations, in the order the mode prefers them
(highest fidelity first). Each step is an alternative to the spec as written (not cumulative), tried in order after the
spec itself; the first one within the cap is the plan:
  {"name": "support 5 Hz", "networks": {NET: OVERRIDE, ...}, "nodes": {NET: WALKER_MODEL, ...}}
A step may also set "hyperperiod_ms": the plan period changes, periodic networks keep their period (their instance counts
follow) and the networks without a period (a once-per-plan chain, e.g. the perception frame) run once per new period.
OVERRIDE: null = drop the network (and its edges); {"period": P} = new rate (window_duration and num_instances follow
unless given); {"as": OTHER} = a lower rung: the network is replaced by network OTHER of the device model gen tree
(its profile and dispatch graph; job and table node names become OTHER, edges follow); keys may combine. "nodes" maps
a (degraded) network to the walker model its table node runs (xw_vq_devices.py table merges it into --nodes).
"""
from __future__ import annotations

import copy
import csv
import glob
import json
import os
import re

DEFAULT_CAPS = {"htp": 0.91, "gpu": 0.91, "cpu_p": 0.91, "cpu_e": 0.91}
CAP_NOTES = {
    "htp": "hard-smoke Smoke 1 (2026-12-02): board NPU busy saturates at ~0.92; the model matches the board within "
           "0.5 ms where it leaves >= 2.8 % slack",
    "gpu": "no GPU saturation data yet: the NPU value",
    "cpu_p": "no A78C saturation data yet: the NPU value",
    "cpu_e": "no A55 saturation data yet: the NPU value",
}
CAP_TARGETS = ()                 # targets with the cap on by default (none: opt-in through the spec or the CLI;
                                 # the VENTUNO studies ran with ("qcs8275",))
SENTINEL_MS = 1e5                # profile values at or above this are XPU-RT's "unsupported" sentinel
EPS = 1e-9


# VENTUNO navigation rungs and their ladder (Q580, Dima 2026-12-03). Rungs (vq-light-percep / percep-rungs-cl): R0 =
# DA-V2 252x448 + CLIPSeg@352; R2 = DA-V2 252x448 + CLIPSeg@160; R3 = DA-V2 210x378 + CLIPSeg@160; R5 = DA-V2 154x266 +
# CLIPSeg@160. The default rung is R2; R0 only as an explicit request. Under pressure, at each navigation rate (requested,
# then lower) the support-net rate degrades first, then the rung (R2 -> R3; from an explicit R0: R0 -> R2 -> R3), the
# rung and support returning to the requested ones at each lower rate; R5 only after every rate (closed-loop knee between
# R3 and R5: R5 loses 0.24 nav success near people). VQ_NAV_RUNGS_NUMERICS: the rungs whose NPU plans passed the golden
# check vs fp32 (a rung outside it is left out of the ladder).
VQ_DEFAULT_RUNG = "R2"
VQ_NAV_RUNGS = ("R0", "R2", "R3")         # the rung steps, in order (R5 is the last resort)
VQ_NAV_LAST_RUNG = "R5"
VQ_NAV_RATES = (20, 15, 10)
VQ_SUPPORT_RATES = (10, 5, 0)
VQ_NAV_RUNGS_NUMERICS = ("R0", "R2", "R3", "R5")


def vq_nav_ladder(rung=None, nav_hz=20, support_hz=0, rates=VQ_NAV_RATES, support_rates=VQ_SUPPORT_RATES,
                  checked=VQ_NAV_RUNGS_NUMERICS):
    """the VENTUNO navigation fidelity ladder from a requested (rung, nav Hz, support Hz), highest fidelity first, as
    (rung, nav_hz, support_hz) tuples; the request itself is the first entry"""
    rung = rung or VQ_DEFAULT_RUNG
    if rung not in VQ_NAV_RUNGS + (VQ_NAV_LAST_RUNG,):
        raise ValueError(f"unknown navigation rung {rung!r}")
    steps = [r for r in VQ_NAV_RUNGS[VQ_NAV_RUNGS.index(rung):] if r in checked] if rung in VQ_NAV_RUNGS else []
    sup = [x for x in support_rates if x <= support_hz] if support_hz else [0]
    out = []
    for f in [x for x in rates if x <= nav_hz]:
        for r in steps:
            for s in sup:
                if (r, f, s) not in out:
                    out.append((r, f, s))
    if VQ_NAV_LAST_RUNG in checked:
        for f in [x for x in rates if x <= nav_hz]:
            for s in sup:
                if (VQ_NAV_LAST_RUNG, f, s) not in out:
                    out.append((VQ_NAV_LAST_RUNG, f, s))
    if not out or out[0] != (rung, nav_hz, support_hz):
        out.insert(0, (rung, nav_hz, support_hz))
    return out


def machine_kind(m: str) -> str:
    """'HTP#0' -> 'htp', 'CPU_P#2' -> 'cpu_p'"""
    return m.split("#", 1)[0].strip().lower()


def parse_cli(s):
    """--util-cap value: None (not given), 'off', a number (every kind), or 'kind=cap,...'"""
    if s is None:
        return None
    s = str(s).strip()
    if s.lower() in ("off", "none", "0", "false"):
        return False
    if "=" not in s:
        v = float(s)
        return {k: v for k in DEFAULT_CAPS}
    out = {}
    for kv in s.split(","):
        if kv.strip():
            k, v = kv.split("=")
            out[k.strip().lower()] = float(v)
    return out


def resolve_caps(spec: dict, cli=None):
    """caps {kind: cap} in force for this spec, or None (no cap). cli: parse_cli() result."""
    if cli is False:
        return None
    hw = spec.get("hardware") or {}
    target = ((hw.get("profile") or {}).get("target") or "").lower()
    sc = hw.get("util_cap", None)
    if sc is False:
        caps = None
    elif isinstance(sc, dict):
        caps = dict(DEFAULT_CAPS)
        caps.update({k.lower(): float(v) for k, v in sc.items()})
    elif isinstance(sc, (int, float)) and not isinstance(sc, bool):
        caps = {k: float(sc) for k in DEFAULT_CAPS}
    else:
        caps = dict(DEFAULT_CAPS) if target in CAP_TARGETS else None
    if isinstance(cli, dict):
        caps = dict(caps or DEFAULT_CAPS)
        caps.update(cli)
    return caps


def planned_misses(dispatches, spec: dict) -> int:
    """jobs of a schedule whose dispatches end after release + window (the spec's networks; a solver's hint fallback can
    return such a schedule). k1-envelope: a spec with hardware.util_cap_no_miss true accepts a step only if this is 0."""
    nets = spec.get("networks") or {}
    win = {n: float(v.get("window_duration") or v.get("period") or 0) for n, v in nets.items()}
    names = sorted(win, key=len, reverse=True)
    late = set()
    rows = list(dispatches.values() if isinstance(dispatches, dict) else dispatches)
    # k1-gran fix: only a job's first dispatch carries release_us (interior groups of a multi-group job have None), and
    # a job released by a frame edge (ViPlanner) carries none at all; reading None as 0 flagged such jobs released after
    # t = 0 as late. The release is the earliest release_us among the job's dispatches, else instance x period.
    jrel = {}
    for d in rows:
        if d.get("release_us") is not None:
            j = str(d.get("job_name", ""))
            jrel[j] = min(jrel.get(j, float("inf")), float(d["release_us"]) / 1000.0)
    for d in rows:
        job = str(d.get("job_name", ""))
        net = next((n for n in names if job.startswith(n) and job[len(n):].isdigit()), None)
        if net is None or not win.get(net):
            continue
        per = float(nets[net].get("period") or 0.0)
        rel = jrel[job] if job in jrel else (float(nets[net].get("start_time", 0.0) or 0.0) + int(job[len(net):]) * per)
        if float(d["start_time"]) + float(d["duration"]) > rel + win[net] + 1e-6:
            late.add(job)
    return len(late)


def schedule_util(dispatches, hyper_ms: float) -> dict:
    """modelled utilisation per machine: summed dispatch durations on that machine / hyperperiod. A dispatch on a
    core group ('GPU#0+CPU_P#0+...') occupies every machine of the group."""
    busy = {}
    rows = dispatches.values() if isinstance(dispatches, dict) else dispatches
    for v in rows:
        for m in str(v["hardware_target"]).split("+"):
            m = m.strip()
            busy[m] = busy.get(m, 0.0) + float(v["duration"])
    return {m: round(b / hyper_ms, 6) for m, b in sorted(busy.items())}


def table_util(ents, hyper_ms: float, hart_device) -> dict:
    """modelled utilisation per device of a walker table: entries (dicts with 'dur' and 'cpus', or xw_table.Entry);
    hart_device(h) names the device of hart h (e.g. 'HTP#0'); a team entry occupies every hart's device."""
    busy = {}
    for e in ents:
        dur = e["dur"] if isinstance(e, dict) else e.dur
        cpus = e["cpus"] if isinstance(e, dict) else e.cpus
        for d in sorted({hart_device(h) for h in cpus}):
            busy[d] = busy.get(d, 0.0) + float(dur)
    return {d: round(b / hyper_ms, 6) for d, b in sorted(busy.items())}


def over_cap(util: dict, caps: dict) -> list:
    """[(machine, util, cap)] for every machine above its kind's cap (kinds without a cap are not checked)"""
    out = []
    for m, u in sorted(util.items()):
        c = caps.get(machine_kind(m))
        if c is not None and u > c + EPS:
            out.append((m, u, c))
    return out


# ---------------------------------------------------------------------------------------------- lower bound (pre-screen)
def _profile_groups(gen_root, hw, target, node):
    """{width: [group ms]} of one network on one profile hw tag from the device model gen tree (None = sentinel)"""
    out = {}
    base = f"{gen_root}/profile/{hw}/{target}/{node}/{node}.int8/{node}_{target}_{hw}_{node}.int8"
    for d in glob.glob(f"{base}/topo_*"):
        w = len(os.path.basename(d).split("_")) - 1
        p = f"{d}/results.csv"
        if not os.path.exists(p):
            continue
        ms = []
        with open(p) as f:
            for r in csv.DictReader(f):
                t = float(r["mean_time"])
                ms.append(None if t >= SENTINEL_MS else t)
        out[w] = ms
    return out


def lower_bound_util(spec: dict) -> dict:
    """lower bound of each device kind's utilisation before solving: the work of every op range (group) that only one
    machine kind can run, at its cheapest width on that kind, times the network's instances per hyperperiod, over
    (hyperperiod x machines of that kind). Needs the VENTUNO device model gen tree (hardware.profile.gen_root); {} if
    absent. A cross-kind core group (GPU + A78C split, topo width 5 on the GPU hw tag) counts for the GPU."""
    hw = spec.get("hardware") or {}
    prof = hw.get("profile") or {}
    gen_root, target = prof.get("gen_root"), prof.get("target")
    if not gen_root or not target or not os.path.isdir(f"{gen_root}/profile"):
        return {}
    H = float(spec["hyperperiod_ms"])
    kind_hw = {k.lower(): v for k, v in (hw.get("profile_hw") or {}).items()}
    nmach = {k.lower(): int(v) for k, v in (hw.get("machines") or {}).items()}
    work = {}
    for name, net in spec["networks"].items():
        node = net.get("identifier", name)
        inst = int(net.get("num_instances") or 1)
        per_kind = {}
        for kind, tag in kind_hw.items():
            per_kind[kind] = _profile_groups(gen_root, tag, target, node)   # gpu: width 5 = the split group
        nG = max((len(ms) for g in per_kind.values() for ms in g.values()), default=0)
        for gi in range(nG):
            best = {}
            for kind, g in per_kind.items():
                ts = [ms[gi] for w, ms in g.items() if gi < len(ms) and ms[gi] is not None]
                if ts:
                    best[kind] = min(ts)
            if len(best) == 1:
                (k, t), = best.items()
                work[k] = work.get(k, 0.0) + inst * t
    return {k: round(w / (H * max(1, nmach.get(k, 1))), 6) for k, w in sorted(work.items())}


def lower_bound_over(spec: dict, caps: dict) -> list:
    lb = lower_bound_util(spec)
    return [(k, u, caps[k]) for k, u in sorted(lb.items()) if k in caps and u > caps[k] + EPS]


# ---------------------------------------------------------------------------------------------- ladder
def ladder(spec: dict) -> list:
    return list(((spec.get("scheduler") or {}).get("fidelity_ladder")) or [])


def apply_step(spec: dict, step: dict) -> dict:
    """the spec with one ladder step applied (see the module doc); the input is not modified"""
    S = copy.deepcopy(spec)
    S.get("scheduler", {}).pop("fidelity_ladder", None)
    if "hyperperiod_ms" in step:                    # a new plan period (e.g. a lower rate of a once-per-period chain):
        S["hyperperiod_ms"] = float(step["hyperperiod_ms"])   # periodic networks keep their rate, so their count follows
        for v in S["networks"].values():
            if v.get("period"):
                v["num_instances"] = int(round(S["hyperperiod_ms"] / float(v["period"])))
    H = float(S["hyperperiod_ms"])
    nets = S["networks"]
    for name, ov in (step.get("networks") or {}).items():
        if name not in nets:
            raise ValueError(f"fidelity_ladder step {step.get('name')!r}: no network {name}")
        if ov is None:
            del nets[name]
            S["edges"] = [e for e in (S.get("edges") or []) if name not in (e["from"], e["to"])]
            continue
        v = nets[name]
        if "as" in ov:                              # a lower rung: the network becomes OTHER (profile, graph, name)
            other = ov["as"]
            v["identifier"] = other
            p = v.get("dispatch_deps_path")
            if p and f"/vmfb/{name}/" in p:
                root, rest = p.split(f"/vmfb/{name}/", 1)
                v["dispatch_deps_path"] = f"{root}/vmfb/{other}/" + rest.replace(f"{name}.int8", f"{other}.int8")
            S["networks"] = nets = {(other if k == name else k): x for k, x in nets.items()}
            S["edges"] = [{**e, "from": other if e["from"] == name else e["from"], "to": other if e["to"] == name else e["to"]}
                          for e in (S.get("edges") or [])]
            name = other
        if "period" in ov:
            v["period"] = float(ov["period"])
            v["window_duration"] = float(ov.get("window_duration", ov["period"]))
            v["num_instances"] = int(ov.get("num_instances", round(H / float(ov["period"]))))
        for k in ("window_duration", "num_instances"):
            if k in ov and "period" not in ov:
                v[k] = ov[k]
    for i, n in enumerate(nets.values()):          # keep ids dense in insertion order
        if "id" in n:
            n["id"] = i
    return S


def record(caps, util, over, status, steps_tried, chosen=None, spec_path=None, nodes=None, lb=None):
    """the util_cap record written beside a schedule (and into a degraded schedule's metadata)"""
    return {"caps": caps, "cap_notes": {k: CAP_NOTES.get(k, "") for k in caps},
            "util": util, "over_cap": [list(x) for x in over], "status": status,
            "degradation": chosen, "degraded_spec": spec_path, "nodes": nodes or {},
            "lower_bound_util": lb or {}, "tried": steps_tried}


def sidecar_path(schedule_json: str) -> str:
    return os.path.splitext(schedule_json)[0] + ".util_cap.json"


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
