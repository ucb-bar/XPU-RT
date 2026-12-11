#!/usr/bin/env python3
"""power-pareto energy-profiling harness, table side (2026-12-03, Dima's request via the main session): per schedulable
node (model x device kind x team width x fidelity rung) the walker tables, mode sequence and models file of ONE board run
that measures the node's energy per job and its static (in-use) power, lock-in style:

  OFF  table: the reference job only (VAD once per H on A55 5, ~0.01 W; it is in every table, so it cancels)
  ON_k tables: OFF + the node at fixed rate k (duty about 0.15 / 0.35 / 0.6 / 0.85 of the node's profiled job time,
       every instance a gated root at k x period) and back to back (instances chained, only the first gated: duty ~1)
  sequence: OFF, ON, OFF, ON, ... with the rate order rotated every cycle, every block BLOCK_S (2.4 s) long, ending OFF.
Each ON block is differenced against its two neighbouring OFF blocks (ep_analyze.py), so slow idle drift and the 6.9 /
7.5 W idle-level jumps cancel or are detected; the slope of block power vs measured rate is the energy per job, the
intercept the device's in-use static power. The same run gives the node's in-walker job times (latency profile).

A family is several node variants profiled in one run (shared OFF blocks), e.g. the map on A55 / A78C / GPU.
Walker flags of the harness: --shed 0 --defer 0 (every job runs), no switch prewarm; models file = only the node's model
lines (with the env lines in force where they stand in their source models file) + the reference VAD.

  ep_tables.py NODE_OR_FAMILY [--cycles C] -> /scratch2/dima/power_pareto/eph/<name>/{*.table, list.txt, seq.txt,
                                               ep.models, meta.json}
  ep_tables.py --list"""
import json, math, os, sys
sys.path.insert(0, "/scratch2/dima/power_pareto/XPU-RT/runtime/walker/tools")
import xw_table as xt

EP = "/scratch2/dima/power_pareto/eph"
BLOCK_S = 2.4
DUTIES = (0.04, 0.12, 0.3, 0.6, 0.85)
PPM = "/scratch2/dima/power_pareto/stage/tabs/pp.models"           # case-tables models (whisper-npu wn3 stack) + additions
HSM = "/scratch2/dima/hard_smoke/board/tabs/R0_S.models"             # hard-smoke (older plans: CLIPSeg@352, sups2, ft3 student)
HSB = "/scratch2/dima/hard_smoke/board/tabs/R2_B.models"             # hard-smoke support DINOv2-B
CS = "/scratch2/dima/case_study/tables"
SRC = {"X": f"{CS}/solve/X_R3_25_5/cpsat.table", "E2": f"{CS}/solve/E_R2_15_0/cpsat.table",
       "G5": f"{CS}/solve/G_R5_10_0/cpsat.table", "C": f"{CS}/tabs/cmd/C_E_R2_15_0.table",
       "hsR0": "/scratch2/dima/hard_smoke/board/tabs/x_R0_10_S10.table", "hsB": "/scratch2/dima/hard_smoke/board/tabs/x_R2_15_B10.table"}
NPU, GPU, REFCPU = 16, 18, 5
WAKE = "/scratch2/dima/whisper_npu/tabs/rt_npu3/plan.json"


def groups_of(src, node):
    """[(u0, u1, ms)] of instance 0 of `node` in a source table, in group order"""
    T = xt.read_table(SRC[src])
    ni = [i for i, n in enumerate(T["nodes"]) if n["name"] == node][0]
    es = sorted((e for e in T["ents"] if e["node"] == ni and e["inst"] == 0), key=lambda e: e["group"])
    return [(e["u0"], e["u1"], e["dur"]) for e in es]


def step(node, model, cpus, grp):
    return {"node": node, "model": model, "cpus": list(cpus), "groups": grp}


def npu_node(name, src, node, model, models_src, model_line=None, kind_desc=None):
    return {"name": name, "kind": "H", "width": 1, "models_src": models_src, "model_lines": [model_line or model],
            "steps": [step(node, model, [NPU], groups_of(src, node))], "desc": kind_desc or f"{model} on the NPU"}


WENC = json.load(open(WAKE))["npu_asr"]["profile"]
WENC_G = [(u0, u1, ms) for (u0, u1), ms in zip(WENC["wenc_groups"], WENC["wenc_ms"])]
B4, B2, B1, L2, L1 = [0, 1, 2, 3], [0, 1], [0], [4, 5], [4]


def asrn(name, cpus, dec_ms):
    """NPU-encoder ASR form: mel (4 threads on the team) -> wenc (7 NPU groups) -> decode on the team"""
    return {"name": name, "kind": "H+" + ("B" if cpus[0] < 4 else "L"), "width": len(cpus), "models_src": PPM,
            "model_lines": ["asr", "wenc@H"], "event": True,
            "steps": [step("asr", "asr", cpus, [(0, 1, 8.0)]), step("wenc", "wenc@H", [NPU], WENC_G),
                      step("asr", "asr", cpus, [(1, 2, dec_ms)])],
            "desc": f"whisper tiny.en NPU-encoder form, mel + decode on cpus {cpus}"}


def asrc(name, cpus, ms):
    return {"name": name, "kind": "B" if cpus[0] < 4 else "L", "width": len(cpus), "models_src": PPM, "model_lines": ["asrc"],
            "event": True, "steps": [step("asr", "asrc", cpus, [(0, 1, ms)])], "desc": f"whisper.cpp CPU form on cpus {cpus}"}


def cpu1(name, node, model, cpus, ms, kind, desc):
    return {"name": name, "kind": kind, "width": len(cpus) if kind != "G" else 1, "models_src": PPM, "model_lines": [model],
            "steps": [step(node, model, cpus, [(0, 1, ms)])], "desc": desc}


NODES = [
    npu_node("stu_dg5", "X", "stu", "stu", PPM, "stu@H", "perceptive DiffuseLoco dg5 ft3 2-pass student (case study), NPU"),
    npu_node("stu_ft3", "hsR0", "stu", "stu", HSM, "stu@H", "DiffuseLoco ft3 2-pass student (hard-smoke / power-budget configs), NPU"),
    npu_node("da2_R2", "E2", "da2", "da2", PPM, "da2@H", "DA-V2 252x448 (rung R2), NPU"),
    npu_node("da2m_R3", "X", "da2m", "da2m", PPM, "da2m@H", "DA-V2 210x378 (rung R3), NPU"),
    npu_node("da2s_R5", "G5", "da2s", "da2s", PPM, "da2s@H", "DA-V2 154x266 (rung R5), NPU"),
    npu_node("clips160", "X", "clips", "clips", PPM, "clips@H", "CLIPSeg@160 p4, NPU"),
    npu_node("clip352", "hsR0", "clip", "clip", HSM, "clip@H", "CLIPSeg@352 p5 (rung R0), NPU"),
    npu_node("vipl", "X", "vipl", "vipl", PPM, "vipl@H", "ViPlanner p13k W8A8, NPU"),
    npu_node("supf_s", "X", "sup", "sup", PPM, "sup@H", "support net supf_s (DINOv2-S, 9-layout decoder; case study), NPU"),
    npu_node("sups2", "hsR0", "sup", "sup", HSM, "sup@H", "support net sups2 (DINOv2-S; hard-smoke / power-budget), NPU"),
    npu_node("supb", "hsB", "sup", "sup", HSB, "sup@H", "support net DINOv2-B (hard-smoke), NPU"),
    npu_node("q0", "C", "q", "q0@H", PPM, "q0@H", "Qwen2.5-1.5B parser group g0, NPU"),
    npu_node("qh", "C", "qh", "qh@H", PPM, "qh@H", "Qwen2.5-1.5B parser head, NPU"),
]
FAMILIES = {
    "map": [cpu1("map_L4", "map", "map", [4], 2.09, "L", "EMC map on A55 4"),
            cpu1("map_B0", "map", "map", [0], 1.5, "B", "EMC map on A78C 0 (cpufreq policy0, schedutil)"),
            cpu1("map_B2", "map", "map", [2], 1.5, "B", "EMC map on A78C 2 (cpufreq policy2, ondemand)"),
            cpu1("map_G", "map", "map@G", [GPU], 2.5, "G", "EMC map on the GPU (map@G)")],
    "vad": [cpu1("vad_L4", "vad", "vad", [4], 1.56, "L", "Silero VAD on A55 4"),
            cpu1("vad_B0", "vad", "vad", [0], 1.2, "B", "Silero VAD on A78C 0")],
    "mpc": [cpu1("mpc_S", "mpc", "v4m3@S", B4, 10.28, "S", "sampling MPC v4m3, split form (GPU + A78C x4)"),
            cpu1("mpc_G", "mpc", "v4m3@G", [GPU], 17.3, "G", "sampling MPC v4m3, GPU form"),
            cpu1("mpc_B4", "mpc", "v4m3", B4, 16.4, "B", "sampling MPC v4m3, CPU form on the A78C x4")],
    "asrc": [asrc("asrc_B4", B4, 528.6), asrc("asrc_B2", B2, 900.0), asrc("asrc_B1", B1, 1700.0)],
    "asrn": [asrn("asrn_B4", B4, 75.0), asrn("asrn_B1", [3], 200.0), asrn("asrn_L2", L2, 460.0), asrn("asrn_L1", L1, 840.0)],
}
for n in NODES:
    FAMILIES.setdefault(n["name"], [n])
# event energies of the ASR forms (one command per 2.4 / 4.8 s block, isolated, vs back to back), more cycles
FAMILIES["asrn1"] = [dict(n, counts=[1]) for n in FAMILIES["asrn"]]
FAMILIES["asrc1"] = [dict(n, counts=[1]) for n in FAMILIES["asrc"]]
# C774a: the parser group at low call rates (gaps 0.5-4.8 s): NPU wake-up after idle (H 4.8 s: 3 / 6 / 10 calls)
FAMILIES["q0slow"] = [dict(FAMILIES["q0"][0], name="q0slow", H=4800.0, counts=[3, 6, 10], no_b2b=True,
                           desc="Qwen2.5-1.5B parser group g0, NPU, 0.6-2 calls per s")]


def model_lines(src, names):
    """the env lines of a models file in order + the model lines of `names` (by model name), each where it stands"""
    out = []
    for line in open(src):
        s = line.strip()
        if s.startswith("env "):
            out.append(s)
        elif s.startswith("model "):
            if s.split()[1] in names:
                out.append(s)
    return out


def job_ms(n):
    return sum(sum(g[2] for g in s["groups"]) for s in n["steps"])


def instance(ents, nidx_job, n, k, start, gated, prev_last):
    """entries of instance k of node variant n; returns (first id, last id)"""
    first, prev = None, prev_last
    for s in n["steps"]:
        for gi, (u0, u1, ms) in enumerate(s["groups"]):
            eid = len(ents)
            root = first is None and gated
            preds = [(prev, 0)] if prev is not None else []
            ents.append(xt.Entry(id=eid, node=s["node"], inst=k, group=gi + (1 if (s["node"] == "asr" and u0 == 1) else 0),
                                 job=nidx_job[(s["node"], k)], u0=u0, u1=u1, start=start, dur=ms, rem=ms, rel=start if root else 0.0,
                                 dl=1e9, root=root, cpus=list(s["cpus"]), preds=preds))
            start += ms
            if first is None:
                first = eid
            prev = eid
    return first, prev


def table(path, H, n, count, chained, comment, ref="vad"):
    """OFF reference + `count` instances of variant n (gated every H / count ms, or chained back to back)"""
    ents, jobs = [], {}
    nodes = [("ref", ref, H, H)]
    if n is not None:
        for s in n["steps"]:
            if s["node"] not in [x[0] for x in nodes]:
                nodes.append((s["node"], s["model"], H, H))
    # reference job: VAD every 200 ms on A55 5 (same rate in every table)
    nref = max(1, int(round(H / 200.0)))
    for r in range(nref):
        jobs[("ref", r)] = r
        ents.append(xt.Entry(id=r, node="ref", inst=r, group=0, job=r, u0=0, u1=1, start=200.0 * r, dur=1.6, rem=1.6,
                             rel=200.0 * r, dl=H, root=True, cpus=[REFCPU], preds=[(r - 1, 0)] if r else [(nref - 1, 1)]))
    if n is not None:
        per = H / count
        for k in range(count):
            for s in n["steps"]:
                jobs.setdefault((s["node"], k), len(jobs))
        prev = None
        for k in range(count):
            _, last = instance(ents, jobs, n, k, 0.0 if chained else k * per, (not chained) or k == 0, prev)
            prev = last
        # the first instance of the next epoch waits for the last one of this epoch (no overlap across epochs)
        firsts = [e for e in ents if e.node == n["steps"][0]["node"] and e.inst == 0 and e.u0 == n["steps"][0]["groups"][0][0]]
        firsts[0].preds.append((prev, 1))
        # deadlines: the epoch end (the harness measures energy, not deadlines)
        for e in ents[nref:]:
            e.dl = H
        # names in xw_table must be node names; model per node fixed by the node list
    xt.write_table(path, H, 1, 0, 0.0, nodes, len(jobs), ents, comment=comment)


def build(name, cycles, duties=DUTIES):
    fam = FAMILIES[name]
    out = f"{EP}/{name}"
    os.makedirs(out, exist_ok=True)
    srcs = {}
    for n in fam:
        srcs.setdefault(n["models_src"], set()).update(n["model_lines"])
    lines = [f"# power-pareto energy-profiling harness, family {name}: models of {', '.join(n['name'] for n in fam)} + reference VAD"]
    for src, names in srcs.items():
        lines += [f"# from {src}"] + model_lines(src, names)
        lines.append("env HTP_F16HMX= HTP_HOIST= HTP_SDPA_HMX= HTP_BMM_HMX= HTP_Q8X= HTP_Q8V= HTP_Q8ARENA_CUTS=")
    # reference job model: the VAD, except for the VAD family (one silero graph per model: two VAD nodes on two harts
    # at once trip a GGML assert), which takes the EMC map as its reference
    ref = "map" if any(st["model"] == "vad" for n in fam for st in n["steps"]) else "vad"
    lines += model_lines(PPM, {ref})
    if any(n.get("event") for n in fam):
        lines.append("event asr asrc wenc")
    open(f"{out}/ep.models", "w").write("\n".join(lines) + "\n")
    tabs = [("OFF", None, 0, False, 0.0)]
    meta = {"family": name, "block_s": BLOCK_S, "variants": {}, "tables": []}
    for n in fam:
        t = job_ms(n)
        H = n.get("H") or (200.0 if t <= 40.0 else (2400.0 if t <= 600 else 4800.0))
        counts = n.get("counts") or sorted({max(1, int(round(H * d / t))) for d in duties})
        b2b = max(1, int(math.floor(H / t)))
        rates = [(c, False) for c in counts if c < b2b] + ([] if n.get("no_b2b") else [(b2b, True)])
        meta["variants"][n["name"]] = {"desc": n["desc"], "kind": n["kind"], "width": n["width"], "H_ms": H,
                                       "est_job_ms": round(t, 3), "steps": n["steps"]}
        for c, ch in rates:
            tabs.append((f"{n['name']}__{'b2b' if ch else 'r'}{c}", n, c, ch, H))
    epoch_tab = {}
    for i, (tn, n, c, ch, H) in enumerate(tabs):
        Hh = H or 200.0
        if tn == "OFF":
            Hh = 200.0
        table(f"{out}/{tn}.table", Hh, n, c, ch, f"power-pareto ep {name}: {tn}" + (f" ({c} per {Hh:g} ms, {'chained' if ch else 'gated'})" if n else " (reference only)"), ref=ref)
        epoch_tab[i] = Hh
        meta["tables"].append({"i": i, "name": tn, "variant": n and n["name"], "count": c, "chained": ch, "H_ms": Hh,
                               "rate_planned_hz": (1000.0 * c / Hh) if n else 0.0})
    open(f"{out}/list.txt", "w").write(",".join(f"{t[0]}.table" for t in tabs) + "\n")
    on = list(range(1, len(tabs)))
    seq, ne, blocks = [], 0, []
    for cyc in range(cycles):
        rot = on[cyc % len(on):] + on[:cyc % len(on)] if cyc else on
        for i in rot:
            for j in (0, i):
                k = max(1, int(round(BLOCK_S * 1000 / epoch_tab[j])))
                seq.append(f"{j}:{k}"); ne += k; blocks.append(j)
    k = int(round(BLOCK_S * 1000 / 200.0)); seq.append(f"0:{k}"); ne += k; blocks.append(0)
    open(f"{out}/seq.txt", "w").write(",".join(seq) + f" {ne}\n")
    meta["seq"] = ",".join(seq); meta["epochs"] = ne; meta["blocks"] = blocks
    meta["est_run_s"] = round(sum(int(x.split(':')[1]) * epoch_tab[int(x.split(':')[0])] for x in seq) / 1000, 1)
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
    return meta


if __name__ == "__main__":
    if sys.argv[1] == "--list":
        for k, v in FAMILIES.items():
            print(k, [n["name"] for n in v])
        sys.exit()
    fam = len(FAMILIES[sys.argv[1]]) > 1
    cyc = int(sys.argv[sys.argv.index("--cycles") + 1]) if "--cycles" in sys.argv else (2 if fam else 3)
    m = build(sys.argv[1], cyc, (0.05, 0.25, 0.6) if fam else DUTIES)
    print(sys.argv[1], "tables", len(m["tables"]), "blocks", len(m["blocks"]), "est run s", m["est_run_s"])
