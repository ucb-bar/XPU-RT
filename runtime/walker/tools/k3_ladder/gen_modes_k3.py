#!/usr/bin/env python3
"""k3-ladder (copy of k1_envelope/gen_modes.py with the K3 hart counts: X100 8 + A100 8 = 16 harts): XPU-RT mode workloads of the
dynamic-workload scenario on the SpacemiT K3 (xw_k3_devices.py device model),
with the fidelity ladder each mode degrades along under the utilisation cap (xpu-rt/util_cap.py).

Every network is periodic with window = period (hard deadline). The navigation frame is depth (da2 | da2s) and
segmentation (clips | none) -> ViPlanner, with frame edges (instance k waits for k), so a frame finishes within its period.
VAD runs every 100 ms on the 4 queued 32 ms frames of that interval (its profile is 4 frames). Hyperperiod 2000 ms
(navigation down to 0.5 Hz, student down to 25 Hz).
Modes (vq-rt-gantt + the k1-envelope brief):
  E  easy trail             student, map 10 Hz, VAD, navigation
  V  vegetation + support   E + DINOv2-S support net
  G  gap / rubble + MPC     E + gmpc
  O  overlap                E + support + MPC (the parser chain is placed into the solved table by insert_chain.py)
As written = VENTUNO's unbudgeted fidelity: student 50 Hz, R2 at 10 Hz, support 10 Hz, MPC M3 (N256 H25 D4) 50 Hz.
Ladder order (first = most preferred; a later knob in this list degrades first):
  student rate (50 > 25 Hz), navigation rate (10 > 5 > 2 > 1 > 0.5 Hz), navigation rung (R2 > R5 > G2),
  MPC (M3 50 > M2 50 > N64 D2 50 (reduced sampling) > M3 25 > M2 25 > M3 10 > M2 10 Hz), support rate (10 > 5 > 2 > 1 > 0.5 Hz).
Steps that change the student or MPC rate, and the N64 MPC, have no closed-loop validation: their names say 'unvalidated'. Steps that fail the
hart-time bound (bound(): necessary conditions, incl. the frame chain within its window) are left out of the XPU-RT ladder and listed in wl.json _pruned_by_bound.

  gen_modes.py PROFILE.json OUTDIR [--student stu|stu8] [--depth-suffix _i8] [--modes E,V,G,O]
"""
import argparse
import itertools
import json
import os

H = 2000.0
CAP = 0.91
NH = {"X": 8, "A": 8}
NTOT = sum(NH.values())
RUNGS = {"R2": ("da2", "clips"), "R5": ("da2s", "clips"), "G2": ("da2s", None)}
STU_RATES = [50, 25]
NAV_RATES = [10, 5, 2, 1, 0.5]
NAV_RUNGS = ["R2", "R5", "G2"]
MPC_LEVELS = [("M3", 50), ("M2", 50), ("N64", 50), ("M3", 25), ("M2", 25), ("M3", 10), ("M2", 10)]
SUP_RATES = [10, 5, 2, 1, 0.5]


def per(hz):
    p = 1000.0 / hz
    return {"period": p, "window_duration": p, "num_instances": int(round(H / p))}


def nets_of(key, stu, dsuf, ssuf=""):
    """network set + frame edges of one step key = (stu_hz, nav_hz, rung, mpc | None, sup_hz | None)"""
    shz, nhz, rung, mpc, sup = key
    d, s = RUNGS[rung]
    d += dsuf
    s = s + ssuf if s else s
    nets = {stu: per(shz), "map": per(10), "vad": per(10), d: per(nhz), "vipl": per(nhz)}
    edges = [(d, "vipl")]
    if s:
        nets[s] = per(nhz)
        edges.append((s, "vipl"))
    if sup:
        nets["sup"] = per(sup)
    if mpc:
        nets["mpc_" + mpc[0].lower()] = per(mpc[1])
    return nets, edges


def name_of(key):
    shz, nhz, rung, mpc, sup = key
    n = f"{rung} {nhz:g} Hz"
    if sup:
        n += f", support {sup:g} Hz"
    if mpc:
        n += f", MPC {mpc[0]} {mpc[1]} Hz" + (" (unvalidated rate)" if mpc[1] != 50 else "") + \
            (" (unvalidated config)" if mpc[0] == "N64" else "")
    if shz != 50:
        n += f", student {shz} Hz (unvalidated rate)"
    return n


def bound(prof, nets, edges=()):
    """necessary conditions of a step (hart-time, stronger than util_cap.lower_bound_util for teams): every job's fastest
    offered option fits its window; total hart-time (ms x width, cheapest option per job) within the cap of all 8 harts;
    work only one cluster offers within that cluster's cap. Returns (ok, detail, hart-time utilisation)."""
    tot, only = 0.0, {k: 0.0 for k in NH}
    for n, v in nets.items():
        inst = H / v["period"]
        opts = [(k, int(w), sum(ms)) for k, d in prof[n].items() if k in NH for w, ms in d.items() if ms]
        if not opts:
            return False, f"{n}: not offered", None
        tmin = min(t for _, _, t in opts)
        if tmin > v["window_duration"] + 1e-9:
            return False, f"{n}: fastest option {tmin:.1f} ms > window {v['window_duration']:.1f} ms", None
        opts = [o for o in opts if o[2] <= v["window_duration"] + 1e-9]     # only options that meet the window
        hm = min(t * w for _, w, t in opts)
        tot += inst * hm
        ks = {k for k, _, _ in opts}
        if len(ks) == 1:
            only[ks.pop()] += inst * hm
    fast = {n: min(sum(ms) for k, d in prof[n].items() if k in NH for w, ms in d.items() if ms) for n in nets}
    for a, b in edges:                     # a frame chain (depth / seg -> ViPlanner) must fit the consumer's window
        if fast[a] + fast[b] > nets[b]["window_duration"] + 1e-9:
            return False, f"chain {a} -> {b}: {fast[a]:.0f} + {fast[b]:.0f} ms > window {nets[b]['window_duration']:.0f} ms", None
    u = tot / (NTOT * H)
    if u > CAP:
        return False, f"hart-time {u:.3f} of {NTOT} harts > cap {CAP}", u
    for k, w in only.items():
        if w / (NH[k] * H) > CAP:
            return False, f"cluster-{k}-only work {w / (NH[k] * H):.3f} > cap {CAP}", u
    return True, f"hart-time {u:.3f}", u


def keys_for(kind):
    sups = SUP_RATES if kind in ("V", "O") else [None]
    mpcs = MPC_LEVELS if kind in ("G", "O") else [None]
    return [(shz, nhz, rung, mpc, sup) for shz, nhz, rung, mpc, sup in
            itertools.product(STU_RATES, NAV_RATES, NAV_RUNGS, mpcs, sups)]


def override(key0, key, stu, dsuf, ssuf=""):
    """util_cap ladder step: overrides of the as-written networks (rung = {"as": ...} / drop, rates = {"period": P})"""
    shz, nhz, rung, mpc, sup = key
    _, _, rung0, mpc0, _ = key0
    P = 1000.0 / nhz
    ov = {stu: {"period": 1000.0 / shz}}
    d0 = RUNGS[rung0][0] + dsuf
    dep = {"period": P}
    if RUNGS[rung][0] != RUNGS[rung0][0]:
        dep["as"] = RUNGS[rung][0] + dsuf
    ov[d0] = dep
    ov["vipl"] = {"period": P}
    if RUNGS[rung0][1]:
        ov[RUNGS[rung0][1] + ssuf] = None if RUNGS[rung][1] is None else {"period": P}
    if sup:
        ov["sup"] = {"period": 1000.0 / sup}
    if mpc:
        o = {"period": 1000.0 / mpc[1]}
        if mpc[0] != mpc0[0]:
            o["as"] = "mpc_" + mpc[0].lower()
        ov["mpc_" + mpc0[0].lower()] = o
    return ov


def write(prof, out, kind, stu, dsuf, ssuf=""):
    os.makedirs(out, exist_ok=True)
    keys = keys_for(kind)
    key0 = keys[0]
    nets, edges = nets_of(key0, stu, dsuf, ssuf)
    ok0, why0, u0 = bound(prof, nets, edges)
    lad, pruned, used = [], [], set(nets)
    for key in keys[1:]:
        n2, e2 = nets_of(key, stu, dsuf, ssuf)
        ok, why, u = bound(prof, n2, e2)
        if ok:
            lad.append({"name": name_of(key), "networks": override(key0, key, stu, dsuf, ssuf), "_key": list(key[:3]) +
                        [list(key[3]) if key[3] else None, key[4]], "_bound": why})
            used |= set(n2)
        else:
            pruned.append({"name": name_of(key), "bound": why})
    P = {n: prof[n] for n in sorted(used)}
    P["_src"] = {n: (prof.get("_src") or {}).get(n, "") for n in sorted(used)}
    json.dump(P, open(f"{out}/prof.json", "w"), indent=1)
    wl = {"_comment": f"k3-ladder mode {kind} (student {stu}, depth '{dsuf or 'fp16'}'); as written: {name_of(key0)}",
          "hyperperiod_ms": H,
          "scheduler": {"random_seed": 42, "solver_verbosity": 1, "time_limit": 300, "cpsat_time_limit": 300.0,
                        "use_profiled": True, "prune_periodic": False, "restrict_makespan_to_nonperiodic": False,
                        "machine_combination_mode": "shard", "enable_impls": False,
                        "enforce_same_processor_combinations": True, "fidelity_ladder": lad},
          "networks": {n: dict(id=i, **v) for i, (n, v) in enumerate(nets.items())},
          "edges": [{"from": a, "to": b} for a, b in edges],
          "_as_written_bound": why0,
          "_pruned_by_bound": pruned}
    json.dump(wl, open(f"{out}/wl.json", "w"), indent=1)
    return {"as_written": name_of(key0), "as_written_bound": why0, "ladder_steps": len(lad), "pruned": len(pruned),
            "first_step": lad[0]["name"] if lad else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile")
    ap.add_argument("outdir")
    ap.add_argument("--student", default="stu")
    ap.add_argument("--depth-suffix", default="")
    ap.add_argument("--seg-suffix", default="", help="e.g. _i8: the opt-in int8 CLIPSeg@160 node clips_i8")
    ap.add_argument("--modes", default="E,V,G,O")
    a = ap.parse_args()
    prof = json.load(open(a.profile))
    for k in a.modes.split(","):
        print(k, json.dumps(write(prof, f"{a.outdir}/{k}", k, a.student, a.depth_suffix, a.seg_suffix)))


if __name__ == "__main__":
    main()
