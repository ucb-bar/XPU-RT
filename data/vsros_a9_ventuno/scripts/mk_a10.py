#!/usr/bin/env python3
"""A12b A10 arm (vendor QNN kernels + XPU-RT orchestration): cell spec with several HTP lanes, solve, tables.

  mk_a10.py spec FAM        -> a10x/cells/FAM/spec.json + models.txt (lanes = max(2, HTP nodes of the A7 ROS 2 arm))
  mk_a10.py gen             -> a10x/gen (XPU-RT profile tree from a10x/prof/L<lanes>/profile.json, per lane count)
  mk_a10.py table FAM       -> a10x/cells/FAM/{table.txt, warm.txt} from sched.json

Lanes: HTP harts 16, 17, 19, ...; proxy cores per lane from A10_PROXY (comma list, measured order); the solver's CPU
cores are the remaining ones (VQ_A9_CORES written into the cell's env file). The QNN poll budget is the walker's
--qnn-poll-us 9999 (spin up to 10 ms, then interrupt completion).
"""
import collections, json, os, re, sys

A = "/scratch2/dima/vsros_sweep/a9_ventuno"
VS = "/scratch2/dima/vsros_sweep/ventuno"
sys.path.insert(0, f"{A}/modelblaster/harness_k3ir")
import mm_tools as mt  # noqa: E402
import vq_tools as vt  # noqa: E402

LANE_HARTS = [16, 17, 19, 20, 21, 22, 23]
PROXY = [int(c) for c in os.environ.get("A10_PROXY", "3,2,1,0,7,6").split(",")]


def lanes_of(fam):
    nets = os.popen(f"/scratch2/dima/k3_rt/venv/bin/python {A}/scripts/rt_nets_a15.py {fam}").read().strip().split(",")
    return max(2, sum(1 for t in nets if t.split(":")[4] == "qnn_htp"))


def cores(L):
    used = set(PROXY[:L])
    return [c for c in (0, 1, 2, 3) if c not in used], [c for c in (4, 5, 6, 7) if c not in used]


cmd = sys.argv[1]
if cmd == "spec":
    fam = sys.argv[2]
    D = f"{A}/a10x/cells/{fam}"
    os.makedirs(D, exist_ok=True)
    S9 = json.load(open(f"{A}/specs/{fam}.json"))
    L = lanes_of(fam)
    cp, ce = cores(L)
    spec = {"_comment": f"vsros A12b A10 arm on the VENTUNO: family {fam}; networks / periods / horizon as the A9 spec; "
                        f"{L} HTP lanes (proxies on CPUs {PROXY[:L]}), cpu_p {cp}, cpu_e {ce}; A15 vendor selections.",
            "horizon_ms": S9["horizon_ms"], "hyperperiod_ms": S9["hyperperiod_ms"],
            "hardware": {"machines": {"cpu_p": len(cp), "cpu_e": len(ce), "htp": L},
                         "profile_hw": {"cpu_p": "ref_a78", "cpu_e": "ref_a55", "htp": "qnn_htp_v75"},
                         "profile": {"target": "qcs8275", "topo_tag_override": False, "gen_root": f"{A}/a10x/gen_L{L}"},
                         "p_core_speedup": 1.0},
            "scheduler": dict(S9["scheduler"]), "networks": {}, "edges": S9.get("edges", [])}
    for n, v in S9["networks"].items():
        e = dict(v)
        e["dispatch_deps_path"] = f"{A}/a10x/gen_L{L}/vmfb/{n}/qcs8275/xrt/{n}.int8/{n}.int8_dispatch_graph.json"
        spec["networks"][n] = e
    spec["hardware"]["machines"] = {k: v for k, v in spec["hardware"]["machines"].items() if v}
    spec["hardware"]["profile_hw"] = {k: v for k, v in spec["hardware"]["profile_hw"].items() if k in spec["hardware"]["machines"]}
    json.dump(spec, open(f"{D}/spec.json", "w"), indent=1)
    lines = [l for l in open(f"{A}/a10x/models.txt") if l.startswith("model ") and l.split()[1].split("@")[0] in S9["networks"]]
    open(f"{D}/models.txt", "w").write("".join(lines))
    flags = " ".join(f"{LANE_HARTS[k]}:{PROXY[k]}" for k in range(L))
    open(f"{D}/env.sh", "w").write(f'export VQ_A9_CORES="B={",".join(map(str, cp))};L={",".join(map(str, ce))}"\n'
                                   f'LANES={L}\nPROXYFLAGS="--proxy-cpu {",".join(f"{LANE_HARTS[k]}:{PROXY[k]}" for k in range(L))}"\n')
    print(fam, "lanes", L, "proxies", PROXY[:L], "cpu_p", cp, "cpu_e", ce)
elif cmd == "gen":
    for d in sorted(os.listdir(f"{A}/a10x/prof")):
        m = re.match(r"L(\d+)$", d)
        if not m:
            continue
        L = int(m.group(1))
        P = json.load(open(f"{A}/a10x/prof/{d}/profile.json"))
        out = f"{A}/a10x/gen_L{L}"
        for n, byk in P.items():   # every lane gets the concurrent lane-0 profile (lanes are identical workers)
            G = 1
            dd = f"{out}/vmfb/{n}/qcs8275/xrt/{n}.int8"
            os.makedirs(dd, exist_ok=True)
            json.dump({"dot_file": "", "dispatches": {"dispatch_0": {"id": 0, "ordinal": 1, "total": 1, "dependencies": []}}},
                      open(f"{dd}/{n}.int8_dispatch_graph.json", "w"), indent=1)
            for kind, hw in (("B", "ref_a78"), ("L", "ref_a55"), ("H", "qnn_htp_v75")):
                for w in (1, 2, 3, 4):
                    ms = byk.get(kind, {}).get(str(w)) if w == 1 else None
                    ms = ms if ms is not None else [vt.SENTINEL_MS]
                    topo = "topo_" + "_".join(str(i) for i in range(w))
                    pd = f"{out}/profile/{hw}/qcs8275/{n}/{n}.int8/{n}_qcs8275_{hw}_{n}.int8/{topo}"
                    os.makedirs(pd, exist_ok=True)
                    with open(f"{pd}/results.csv", "w") as f:
                        f.write("dispatch_id,module_name,vmfb_path,mlir_path,mean_time,mean_unit,mean_time_ns,returncode,"
                                "log_path,source,op,shape,cycles,cycles_n,cycles_cv_pct,implementation\n")
                        f.write(f"0,{n}$dispatch_0_{hw}_k3ir_group,,,{ms[0]:.6f},ms,{ms[0] * 1e6:.1f},0,,vq,k3ir_group,"
                                f"node={n} group=0,0,3,0,harness_k3ir\n")
        print("gen", out, len(P))
elif cmd == "table":
    fam = sys.argv[2]
    D = f"{A}/a10x/cells/{fam}"
    spec = json.load(open(f"{D}/spec.json"))
    nets, H = spec["networks"], spec["horizon_ms"]
    groups = json.load(open(f"{VS}/a10/groups.json"))
    for n in nets:                       # groups of the busy-free names: NAME@K -> [[0, 2]] (ORT / QNN: glue + one unit)
        for k in "BLH":
            groups.setdefault(f"{n}@{k}", {"groups": [[0, 2]]})
    Dd = json.load(open(f"{D}/sched.json"))["dispatches"]
    known = list(nets)
    rows = collections.defaultdict(dict)
    for k, v in Dd.items():
        node, inst = mt.split_job(v["job_name"], known)
        rows[(node, inst)][int(k.rsplit("_dispatch_", 1)[1])] = v
    ents, jobs, last, eid = [], {}, {}, 0
    for node, inst in sorted(rows, key=lambda x: (known.index(x[0]), x[1])):
        gs = rows[(node, inst)]
        T = nets[node].get("period") or H
        Dl = nets[node].get("window_duration") or H
        jobs[(node, inst)] = len(jobs)
        durs = [float(gs[g]["duration"]) for g in range(len(gs))]
        for g in range(len(gs)):
            v = gs[g]
            harts = sorted(vt.machine_hart(m) for m in v["hardware_target"].split("+"))
            gr = groups[vt.resolve(groups, node, vt.hart_kind(harts[0]))]["groups"]
            ents.append(mt.Entry(id=eid, node=node, inst=inst, group=g, job=jobs[(node, inst)], u0=gr[g][0], u1=gr[g][1],
                                 start=float(v["start_time"]), dur=durs[g], rem=sum(durs[g:]), rel=inst * T,
                                 dl=inst * T + Dl, root=(g == 0), cpus=harts, preds=[(eid - 1, 0)] if g else []))
            eid += 1
        last[(node, inst)] = eid - 1
    ninst = collections.Counter(n for n, _ in rows)
    for e in ents:
        if e.group == 0:
            e.preds.append((last[(e.node, e.inst - 1)], 0) if e.inst > 0 else (last[(e.node, ninst[e.node] - 1)], 1))
    for a, b in [(x["from"], x["to"]) for x in spec["edges"]]:
        for e in ents:
            if e.node == b and e.group == 0 and (a, e.inst) in last:
                e.preds.append((last[(a, e.inst)], 0))
    nl = [(n, n, nets[n].get("period") or H, nets[n].get("window_duration") or H) for n in known]
    mt.write_table(f"{D}/table.txt", H, 1, 0, 0.0, nl, len(jobs), ents, comment=f"A12b A10 {fam}: CP-SAT warm-best")
    wents, first = [], {}
    for e in ents:
        if e.inst == 0 and e.group == 0:
            first[e.node] = e.cpus
    for j, n in enumerate(known):
        gr = groups[vt.resolve(groups, n, vt.hart_kind(first[n][0]))]["groups"]
        wents += mt.chain_entries(n, gr, first[n], job_base=j, eid_base=len(wents), root_gate=False)
    mt.write_table(f"{D}/warm.txt", 0.0, 1, 0, 0.0, nl, len(known), wents, comment=f"A12b A10 {fam}: warm-up")
    print(fam, len(ents), "entries; harts", sorted({c for e in ents for c in e.cpus}))
