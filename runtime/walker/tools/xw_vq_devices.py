#!/usr/bin/env python3
"""VENTUNO Q (QCS8275) device model of the canonical walker for XPU-RT: profiles -> XPU-RT profile tree + spec,
schedule -> walker table, and the one-lane-per-network baseline table.

Devices (walker --platform vq):
  B  Cortex-A78C, XPU-RT machine kind cpu_p, harts 0-3, team widths 1 / 2 / 4 (NEON plans, `run` / `ddpm` models)
  L  Cortex-A55,  cpu_e, harts 4-5, widths 1 / 2 (CPUs 6 / 7 carry the GPU / NPU proxy threads)
  H  Hexagon v75 NPU, htp: ONE serial device = one machine (hart 16, proxy on CPU 7). The walker serialises htp ranges
     of all H lanes (process mutex), and XPU-RT plans it as a single machine: `hardware.serial_devices: ["htp"]` makes
     the scheduler refuse machines.htp > 1 (N HTP machines would be planned as N parallel NPUs, which the hardware never
     runs). Our own kernels (hrun / hddpm models).
  G  Adreno 623, gpu: one machine (hart 18, proxy on CPU 6): QNN GPU contexts (`qrun gpu`) or our aocl plans (`grun`).
  S  (vq-integ2) GPU + A78C x4 at once: the gmpc CPU+GPU split (walker model NAME@S on a B0-3 team entry, its GPU launch /
     poll on a proxy thread on CPU 6). One cross-kind core group GPU#0 + CPU_P#0-3 (spec hardware.combined_devices),
     timed from the gpu_a623 profile at width 5 (PROFILE kind "S", width "5"); it overlaps every G entry and every B
     group, so the solver blocks both for its window. Table entries go to harts 0-3; the node's model is written as
     MODEL@S (one device per node and table: a node with S and non-S entries is refused).

Cost model of an NPU group (a contiguous op range run as one htp range):
  t = in-walker profile of the group (chain table, each group its own range with the host sync: the per-call cost
      0.005 ms and per-cut cost 0.01 ms (polled, C542 / C543) are inside the measurement)
    + --h-call-ms / --h-cut-ms only when the group times are not in-walker numbers (e.g. summed per-op DSP times)
    + --h-preempt-ms on every group after a cut (optional preemption-cost model: a cut is a point where another job may
      take the NPU; a QNN context switch measurement is ~4.4 ms; our htp kind does not switch contexts, so the
      default is 0 and the option is a sensitivity knob, charged conservatively to every cut).
A kind offers a network only if it implements the same cut (same group count) as every other kind of that network;
a kind with a different group count is marked unsupported (XPU-RT's sentinel) for that network.
vq-offload (2026-12-02): cross-kind op-range groups. A kind's group list may hold null for groups it does not offer (the
group is XPU-RT's sentinel on that kind), so a network's op ranges can run on different kinds in one job (the walker's
xlink hand-off copies the live tensors; NAME@K models of the same plan). PROFILE "_deps": {node: [[pred groups of g],
...]} makes the network's groups a DAG instead of a chain (independent ranges, e.g. CLIPSeg's per-prompt decoder
branches, may run on different kinds at once; the last group must be the only sink). WORKLOAD "scheduler.handoff_ms"
(XPU-RT's kind-to-kind hand-off cost) is kept by `spec`.

  xw_vq_devices.py gen PROFILE.json --out GEN [--h-call-ms 0] [--h-cut-ms 0] [--h-preempt-ms 0]
  xw_vq_devices.py spec WORKLOAD.json --gen GEN --out SPEC.json      (WORKLOAD: networks / periods / deadlines / edges)
  xw_vq_devices.py table SCHED.json SPEC.json GROUPS.json --out T.txt --epochs E --warm W [--nodes node=model,...]
  xw_vq_devices.py baseline SPEC.json GROUPS.json PROFILE.json --place node=hart,... --out T.txt --epochs E --warm W
  xw_vq_devices.py predict T.txt                  planned response / misses per node
Utilisation cap (Q566, xpu-rt/util_cap.py): `table` follows the scheduler's cap record. A schedule the cap degraded
(metadata.util_cap) is tabled from its derived spec, with the walker models of degraded nodes merged into --nodes and
the step named in a table comment; a schedule within the cap gives the same table bytes as before. Either way the cap
record and the table's per-device utilisation go to T.util_cap.json.
PROFILE.json: {node: {kind: {width: [group ms, ...]}}, "_src": {...}, optional "_energy": {node: {kind: {width:
{"energy_mJ", "static_W"}}}} (power-pareto energy-profiling harness; spec -> hardware.power_profile, read by
xpu-rt/power_budget.py)}; GROUPS.json: {model[@K]: {"groups": [[u0, u1], ...]}}.
"""
import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "xpu-rt"))
import xw_table as xt  # noqa: E402
import util_cap  # noqa: E402

TARGET = "qcs8275"
KINDS = {  # kind letter: machine kind, profile hw tag, harts (machine index -> hart), widths
    "B": {"mach": "cpu_p", "hw": "neon_a78", "harts": [0, 1, 2, 3], "widths": (1, 2, 4)},
    "L": {"mach": "cpu_e", "hw": "neon_a55", "harts": [4, 5], "widths": (1, 2)},
    "H": {"mach": "htp", "hw": "mb_htp_v75", "harts": [16], "widths": (1,)},
    "G": {"mach": "gpu", "hw": "gpu_a623", "harts": [18], "widths": (1,)},
}
SPLIT = {"hw": "gpu_a623", "width": 5, "group": ["GPU#0", "CPU_P#0", "CPU_P#1", "CPU_P#2", "CPU_P#3"]}   # vq-integ2
MACH2K = {v["mach"].upper(): k for k, v in KINDS.items()}
SENTINEL_MS = 1e6   # XPU-RT profile_loader: unsupported on this hw / topology


def hart_kind(h):
    return "G" if h == 18 else "H" if h >= 16 else ("L" if h >= 4 else "B")


def entry_kind(harts):
    """kind of a scheduled group: S = the cross-kind GPU + A78C group (vq-integ2), else the kind of its harts"""
    return "S" if 18 in harts and len(harts) > 1 else hart_kind(harts[0])


def machine_hart(m):
    k, i = re.match(r"(CPU_P|CPU_E|HTP|GPU)#(\d+)", m).groups()
    return KINDS[MACH2K[k]]["harts"][int(i)]


def resolve(groups, model, kind):
    k = f"{model}@{kind}"
    return k if k in groups else (model if model in groups else None)


def h_costs(ms, call=0.0, cut=0.0, preempt=0.0):
    return [t + call + (cut + preempt if g else 0.0) for g, t in enumerate(ms)]


# ---------------------------------------------------------------------------------------------- gen
def gen(P, out, call=0.0, cut=0.0, preempt=0.0):
    rep = {}
    for node, byk in P.items():
        if node.startswith("_"):
            continue
        nG = max(len(v) for d in byk.values() for v in d.values())
        d = f"{out}/vmfb/{node}/{TARGET}/xrt/{node}.int8"
        os.makedirs(d, exist_ok=True)
        deps = (P.get("_deps") or {}).get(node)
        if deps is not None:
            assert len(deps) == nG and all(all(0 <= q < g for q in dl) for g, dl in enumerate(deps)), f"{node}: bad _deps"
        disp = {f"dispatch_{g}": {"id": g, "ordinal": 1, "total": 1,
                                  "dependencies": [f"dispatch_{q}" for q in deps[g]] if deps is not None
                                  else ([f"dispatch_{g - 1}"] if g else [])}
                for g in range(nG)}
        json.dump({"dot_file": "", "dispatches": disp}, open(f"{d}/{node}.int8_dispatch_graph.json", "w"), indent=1)
        rep[node] = {}
        for kind, K in KINDS.items():
            byw = byk.get(kind, {})
            for w in (1, 2, 3, 4):
                ms = byw.get(str(w)) if w in K["widths"] else None
                if ms is not None and len(ms) != nG:
                    ms = None                       # a different cut: this kind does not offer the network
                if ms is not None and kind == "H":
                    ms = [None if t is None else c for t, c in zip(ms, h_costs([t or 0.0 for t in ms], call, cut, preempt))]
                if ms is not None:
                    rep[node][f"{kind}{w}"] = round(sum(t for t in ms if t is not None), 3)
                    if any(t is None for t in ms):
                        rep[node][f"{kind}{w}_groups"] = [g for g, t in enumerate(ms) if t is not None]
                ms = [SENTINEL_MS if t is None else t for t in ms] if ms else [SENTINEL_MS] * nG
                topo = "topo_" + "_".join(str(i) for i in range(w))
                pd = f"{out}/profile/{K['hw']}/{TARGET}/{node}/{node}.int8/{node}_{TARGET}_{K['hw']}_{node}.int8/{topo}"
                os.makedirs(pd, exist_ok=True)
                with open(f"{pd}/results.csv", "w") as f:
                    f.write("dispatch_id,module_name,vmfb_path,mlir_path,mean_time,mean_unit,mean_time_ns,returncode,"
                            "log_path,source,op,shape,cycles,cycles_n,cycles_cv_pct,implementation\n")
                    for g, t in enumerate(ms):
                        f.write(f"{g},{node}$dispatch_{g}_{K['hw']}_walker_group,,,{t:.6f},ms,{t * 1e6:.1f},0,,vq,"
                                f"walker_group,node={node} group={g},0,3,0,xw_interp\n")
        ms = byk.get("S", {}).get(str(SPLIT["width"]))     # vq-integ2: the split group (GPU + A78C x4)
        if ms is not None and len(ms) != nG:
            ms = None
        if ms is not None:
            rep[node]["S5"] = round(sum(ms), 3)
        ms = ms or [SENTINEL_MS] * nG
        topo = "topo_" + "_".join(str(i) for i in range(SPLIT["width"]))
        pd = f"{out}/profile/{SPLIT['hw']}/{TARGET}/{node}/{node}.int8/{node}_{TARGET}_{SPLIT['hw']}_{node}.int8/{topo}"
        os.makedirs(pd, exist_ok=True)
        with open(f"{pd}/results.csv", "w") as f:
            f.write("dispatch_id,module_name,vmfb_path,mlir_path,mean_time,mean_unit,mean_time_ns,returncode,"
                    "log_path,source,op,shape,cycles,cycles_n,cycles_cv_pct,implementation\n")
            for g, t in enumerate(ms):
                f.write(f"{g},{node}$dispatch_{g}_{SPLIT['hw']}_walker_group,,,{t:.6f},ms,{t * 1e6:.1f},0,,vq,"
                        f"walker_group,node={node} group={g},0,3,0,xw_interp\n")
        rep[node]["groups"] = nG
    dm = {"h_call_ms": call, "h_cut_ms": cut, "h_preempt_ms": preempt, "offered_ms": rep}
    if P.get("_energy"):                            # power-pareto: profiled energies (energy-profiling harness)
        dm["energy"] = energy_profile(P["_energy"], [n for n in P if not n.startswith("_")])
    json.dump(dm, open(f"{out}/device_model.json", "w"), indent=1)
    return rep


def energy_profile(EN, nodes):
    """PROFILE "_energy" {node: {kind letter: {width: {"energy_mJ", "static_W", ...}}}} -> hardware.power_profile
    {node: {device-set key: {machines: {...}}}} (power_budget.placement_key): H -> htp x1, G -> gpu x1, B w -> cpu_p x w,
    L w -> cpu_e x w, S -> cpu_p+gpu x5 (the split group)"""
    key = {"H": "htp", "G": "gpu", "B": "cpu_p", "L": "cpu_e", "S": "cpu_p+gpu"}
    out = {}
    for n in nodes:
        for k, byw in (EN.get(n) or {}).items():
            for w, e in byw.items():
                ww = str(SPLIT["width"]) if k == "S" else str(w)
                out.setdefault(n, {}).setdefault(key[k], {})[ww] = e
    return out


# ---------------------------------------------------------------------------------------------- spec
def spec(W, genroot, out):
    S = json.load(open(W))
    mach = {KINDS[k]["mach"]: len(KINDS[k]["harts"]) for k in KINDS}
    S["hardware"] = {
        "machines": mach,
        "serial_devices": ["htp"],
        "profile_hw": {KINDS[k]["mach"]: KINDS[k]["hw"] for k in KINDS},
        "profile": {"target": TARGET, "topo_tag_override": False, "gen_root": os.path.abspath(genroot)},
        "p_core_speedup": 1.0,
    }
    dm = f"{genroot}/device_model.json"            # vq-integ2: offer the split group when some network has an S profile
    if os.path.exists(dm) and any("S5" in v for v in json.load(open(dm))["offered_ms"].values()):
        S["hardware"]["combined_devices"] = [SPLIT["group"]]
    if os.path.exists(dm) and json.load(open(dm)).get("energy"):     # power-pareto: profiled energies, when given
        S["hardware"]["power_profile"] = json.load(open(dm))["energy"]
    for n, v in S["networks"].items():
        v["identifier"] = n
        v["dispatch_deps_path"] = f"{os.path.abspath(genroot)}/vmfb/{n}/{TARGET}/xrt/{n}.int8/{n}.int8_dispatch_graph.json"
        v.setdefault("num_instances", int(round(S["hyperperiod_ms"] / v["period"])) if v.get("period") else 1)
    json.dump(S, open(out, "w"), indent=1)
    return S


# ---------------------------------------------------------------------------------------------- tables
def split_job(name, known):
    for n in sorted(known, key=len, reverse=True):
        if name.startswith(n) and name[len(n):].isdigit():
            return n, int(name[len(n):])
    if name in known:                               # vq-integ: a non-periodic network's single job carries no index
        return name, 0
    raise SystemExit(f"job {name}: no network")


def edges_and_order(ents, S):
    nets = S["networks"]
    last = {}
    for e in ents:
        last[(e.node, e.inst)] = max(last.get((e.node, e.inst), -1), e.id)
    for e in ents:
        if e.group:
            continue
        n = nets[e.node].get("num_instances") or 1
        e.preds.append((last[(e.node, e.inst - 1)], 0) if e.inst > 0 else (last[(e.node, n - 1)], 1))
        for ed in S.get("edges") or []:            # frame edge from -> to: instance k waits for instance k
            lag = int(ed.get("lag", 0) or 0)       # k1-gran (opt-in): instance k waits for instance k - lag
            if ed["to"] != e.node:
                continue
            if lag:
                nf = nets[ed["from"]].get("num_instances") or 1
                k = e.inst - lag
                if k >= 0 and (ed["from"], k) in last:
                    e.preds.append((last[(ed["from"], k)], 0))
                elif k < 0 and (ed["from"], k + nf) in last:
                    e.preds.append((last[(ed["from"], k + nf)], 1))
            elif (ed["from"], e.inst) in last:
                e.preds.append((last[(ed["from"], e.inst)], 0))


def nodelist(S, nodes):
    H = S["hyperperiod_ms"]
    return [(n, nodes.get(n, n), v.get("period") or 0.0, v.get("window_duration") or v.get("period") or H)
            for n, v in S["networks"].items()]


def device_of_hart(h):
    k = hart_kind(h)
    return f"{KINDS[k]['mach'].upper()}#{KINDS[k]['harts'].index(h)}"


def table(sched, S, groups, out, epochs, warm, nodes=None, comment=""):
    nodes = dict(nodes or {})
    SJ = json.load(open(sched))
    cap = (SJ.get("metadata") or {}).get("util_cap")
    if cap is None and os.path.exists(util_cap.sidecar_path(sched)):
        cap = json.load(open(util_cap.sidecar_path(sched)))
    if cap and cap.get("status") == "degraded":    # Q566: the plan the cap chose (derived spec, degraded nodes' models)
        S = json.load(open(cap["degraded_spec"]))
        nodes.update(cap.get("nodes") or {})
        comment = (comment + "\n" if comment else "") + (f"util cap {cap['caps']}: degraded to '{cap['degradation'].get('name')}' "
                                                         f"(modelled util {cap['util']})")
    nets = S["networks"]
    D = SJ["dispatches"]
    rows = collections.defaultdict(dict)
    for k, v in D.items():
        node, inst = split_job(v["job_name"], list(nets))
        rows[(node, inst)][int(k.rsplit("_dispatch_", 1)[1])] = v
    ents, jobs, skind = [], {}, {}
    gdeps = {}
    for n, v in nets.items():                       # vq-offload: group DAG from the dispatch graph (chain if absent)
        try:
            dg = json.load(open(v["dispatch_deps_path"]))["dispatches"]
            gdeps[n] = {int(k.rsplit("_", 1)[1]): [int(x.rsplit("_", 1)[1]) for x in d["dependencies"]] for k, d in dg.items()}
        except (KeyError, OSError):
            pass
    for node, inst in sorted(rows, key=lambda x: (list(nets).index(x[0]), x[1])):
        gs = rows[(node, inst)]
        T = nets[node].get("period") or 0.0
        Dl = nets[node].get("window_duration") or T or S["hyperperiod_ms"]
        jobs[(node, inst)] = len(jobs)
        durs = [float(gs[g]["duration"]) for g in range(len(gs))]
        dg = gdeps.get(node) or {g: ([g - 1] if g else []) for g in range(len(gs))}
        first = len(ents)
        for g in range(len(gs)):
            v = gs[g]
            harts = sorted(machine_hart(m) for m in v["hardware_target"].split("+"))
            kind = entry_kind(harts)
            if kind == "S":                         # vq-integ2: the split runs on the A78C team; its GPU proxy is a thread
                harts = [h for h in harts if h != 18]
            skind.setdefault(node, set()).add(kind == "S")
            mk = resolve(groups, nodes.get(node, node), kind)
            if mk is None:
                raise SystemExit(f"{node}{inst} group {g} on {kind}: no walker model (GROUPS has none)")
            gr = groups[mk]["groups"]
            if len(gr) != len(gs):
                raise SystemExit(f"{node}{inst}: {len(gs)} dispatches, {mk} has {len(gr)} groups")
            ents.append(xt.Entry(id=len(ents), node=node, inst=inst, group=g, job=jobs[(node, inst)], u0=gr[g][0],
                                 u1=gr[g][1], start=float(v["start_time"]), dur=durs[g], rem=sum(durs[g:]),
                                 rel=inst * T, dl=inst * T + Dl, root=(g == 0), cpus=harts,
                                 preds=[(first + q, 0) for q in dg[g]]))
    edges_and_order(ents, S)
    nodes = dict(nodes)
    for node, ks in skind.items():                 # vq-integ2: a split node runs MODEL@S (walker: no MODEL@B fallback)
        if ks == {True}:
            nodes[node] = f"{nodes.get(node, node).split('@')[0]}@S"
        elif True in ks:
            raise SystemExit(f"{node}: split (S) and other devices in one table; the walker runs one model per node")
    xt.write_table(out, S["hyperperiod_ms"], epochs, warm, 0.0, nodelist(S, nodes), len(jobs), ents, comment=comment)
    if cap:
        util_cap.write_json(os.path.splitext(out)[0] + ".util_cap.json",
                            {**cap, "table": os.path.abspath(out),
                             "table_util": util_cap.table_util(ents, S["hyperperiod_ms"], device_of_hart)})
    return ents


def baseline(S, groups, P, place, out, epochs, warm, nodes=None, comment=""):
    """every network whole (one group) on its own lane, every instance released at k x period (with the frame)"""
    nodes = nodes or {}
    nets = S["networks"]
    ents, njobs = [], 0
    for node, v in nets.items():
        h = place[node]
        kind = hart_kind(h)
        mk = resolve(groups, nodes.get(node, node), kind)
        gr = groups[mk]["groups"]
        dur = sum(P[node][kind]["1"])
        T, n = v["period"], v.get("num_instances") or 1
        for inst in range(n):
            ents.append(xt.Entry(id=len(ents), node=node, inst=inst, group=0, job=njobs, u0=gr[0][0], u1=gr[-1][1],
                                 start=inst * T, dur=dur, rem=dur, rel=inst * T, dl=inst * T + v["window_duration"],
                                 root=True, cpus=[h], preds=[]))
            njobs += 1
    edges_and_order(ents, S)
    xt.write_table(out, S["hyperperiod_ms"], epochs, warm, 0.0, nodelist(S, nodes), njobs, ents, comment=comment)


def predict(path):
    T = xt.read_table(path)
    G = collections.Counter((e["node"], e["inst"]) for e in T["ents"])
    by = collections.defaultdict(list)
    for e in T["ents"]:
        if e["group"] == G[(e["node"], e["inst"])] - 1:
            by[e["node"]].append(e["start"] + e["dur"] - e["rel"])
    out = {}
    for ni, n in enumerate(T["nodes"]):
        r = sorted(by[ni])
        out[n["name"]] = {"planned_max_ms": round(max(r), 3), "planned_misses": sum(x > n["deadline_ms"] + 1e-9 for x in r),
                          "jobs": len(r), "deadline_ms": n["deadline_ms"]}
    out["_makespan_ms"] = round(max(e["start"] + e["dur"] for e in T["ents"]), 3)
    busy = collections.defaultdict(float)
    for e in T["ents"]:
        busy[hart_kind(e["cpus"][0])] += e["dur"] * (1 if hart_kind(e["cpus"][0]) in "HG" else len(e["cpus"]))
    out["_planned_busy_ms_per_hyper"] = {k: round(v, 3) for k, v in busy.items()}
    return out


def kv(s, conv=str):
    return {a: conv(b) for a, b in (x.split("=") for x in s.split(",") if x)} if s else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["gen", "spec", "table", "baseline", "predict"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--gen")
    ap.add_argument("--h-call-ms", type=float, default=0.0)
    ap.add_argument("--h-cut-ms", type=float, default=0.0)
    ap.add_argument("--h-preempt-ms", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--nodes", default="")
    ap.add_argument("--place", default="")
    ap.add_argument("--comment", default="")
    a = ap.parse_args()
    if a.cmd == "gen":
        print(json.dumps(gen(json.load(open(a.args[0])), a.out, a.h_call_ms, a.h_cut_ms, a.h_preempt_ms), indent=1))
    elif a.cmd == "spec":
        spec(a.args[0], a.gen, a.out)
    elif a.cmd == "table":
        table(a.args[0], json.load(open(a.args[1])), json.load(open(a.args[2])), a.out, a.epochs, a.warm,
              kv(a.nodes), a.comment)
        print(json.dumps(predict(a.out), indent=1))
    elif a.cmd == "baseline":
        baseline(json.load(open(a.args[0])), json.load(open(a.args[1])), json.load(open(a.args[2])),
                 kv(a.place, int), a.out, a.epochs, a.warm, kv(a.nodes), a.comment)
        print(json.dumps(predict(a.out), indent=1))
    else:
        print(json.dumps(predict(a.args[0]), indent=1))


if __name__ == "__main__":
    main()
