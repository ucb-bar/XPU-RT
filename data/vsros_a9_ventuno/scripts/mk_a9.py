#!/usr/bin/env python3
"""A9 VENTUNO: cell specs, walker model files, tables, tuned placement and ROS 2 net strings for the 7 measured cells
(+ bimodal, + legged where they fit).

Kinds (k3ir mm --platform vq, one group per job = the whole network on one kind):
  B = A78C cores 0-3 (neon, widths 1/2/4), L = A55 cores 4-6 (neon, widths 1/2; CPU 7 is reserved for the accelerator
  proxy threads: the htp / aocl proxies busy-poll completion and run the plan's CPU-fallback ops), H = the v75 NPU
  (htp, one lane: hart 16 on CPU 7), G = the Adreno 623 (aocl, hart 18 on CPU 7) where aocl is the network's selected
  backend.

  mk_a9.py spec FAM                 specs/FAM.json from the sweep spec (same networks, periods, instances, horizon,
                                    edges), hardware = the kinds above
  mk_a9.py models FAM               walker/FAM.models (NET run / NET@H hrun / NET@G grun) + groups json
  mk_a9.py table FAM SCHED.json     walker/FAM.table (vq_tools sched_to_table + cross-network edges as preds)
  mk_a9.py tuned FAM                A6 tuned placement on the selected backends -> ros nets string
  mk_a9.py default FAM              A5 default nets string (neon, cpu -1, width 1)
"""
import collections, csv, json, os, sys

A = "/scratch2/dima/vsros_sweep/a9_ventuno"
OLD = "/scratch2/dima/vsros_sweep/ventuno/specs"
MB = f"{A}/modelblaster"
os.environ["VQ_A9"] = "1"
sys.path.insert(0, f"{MB}/harness_k3ir")
import mm_tools as mt  # noqa: E402
import vq_tools as vt  # noqa: E402

BOARD = "/home/arduino/vq/vsros/a9"
PROFILE = os.environ.get("A9_PROFILE", "profile_a12.json")   # A12: periodic-form profiles (profile.json = A9 back-to-back)
GEN = os.environ.get("A9_GEN", "gen_a12")      # A12: periodic-form profiles (gen = the A9 back-to-back tree)
STAGE = "nhwc"
PROXY_CPU = 7


def selection():
    sel = {}
    for r in csv.DictReader(open(f"{A}/results/selection_table.csv")):
        sel.setdefault(r["network"], {})[r["config"]] = r
    return sel


def stage_of(net, sel):
    """the plan stage of a network's build (A13a: fp32 for the trained mlp_control / _sd; nhwc otherwise)"""
    for r in sel.get(net, {}).values():
        return r.get("stage") or STAGE
    return STAGE


def selected(net, sel):
    if net not in sel:      # legged networks (K3 plans, accuracy in REPORT 13 / 16): fastest kind of the walker profile
        P = json.load(open(f"{A}/profile/{PROFILE}")).get(net, {})
        best = min(((sum(v), k, w) for k, d in P.items() if k in ("B", "L", "H", "G") for w, v in d.items()), default=None)
        return None if best is None else ("htp" if best[1] == "H" else f"{best[1].lower().replace('b', 'b')}{best[2]}")
    for c, r in sel[net].items():
        if r["selected"] == "True":
            return c
    return None


def correct(net, cfg, sel):
    r = sel.get(net, {}).get(cfg)
    return r is not None and r["correct"] == "True"


def mk_spec(fam):
    S = json.load(open(f"{OLD}/{fam}_cpu.json"))
    sel = selection()
    gpu = any(selected(n, sel) == "aocl" for n in S["networks"])
    S["_comment"] = (f"vsros_sweep A9/A12 (VENTUNO Q, our best stack): family '{fam}', networks / periods / instances / horizon "
                     "verbatim from the sweep's cpu spec; machines = neon A78C x3 (cpu_p: CPUs 0, 1, 3; CPU 2 = HTP proxy "
                     "and CPU-fallback ops), neon A55 x4 (cpu_e), htp v75 NPU (one lane)" + (", aocl Adreno 623" if gpu else "") +
                     "; one dispatch per network job (k3ir mm walker group).")
    # A12: HTP proxy hart 16 on CPU 2 (fallback ops inline there): solver cores B 0,1,3 (cpu_p 3) and L 4-7 (cpu_e 4)
    mach = {"cpu_p": 3, "cpu_e": 4, "htp": 1}
    if gpu:
        mach["gpu"] = 1
    S["hardware"]["machines"] = mach
    S["hardware"]["profile_hw"] = {k: vt.HW[c] for c, k in vt.MACH.items() if k in mach}
    S["hardware"]["profile"] = {"target": vt.TARGET, "topo_tag_override": False, "gen_root": f"{A}/{GEN}"}
    for n, v in S["networks"].items():
        v["dispatch_deps_path"] = f"{A}/{GEN}/vmfb/{n}/{vt.TARGET}/xrt/{n}.int8/{n}.int8_dispatch_graph.json"
    os.makedirs(f"{A}/specs", exist_ok=True)
    json.dump(S, open(f"{A}/specs/{fam}.json", "w"), indent=1)
    return S


def mk_models(fam, nets=None):
    S = json.load(open(f"{A}/specs/{fam}.json")) if nets is None else {"networks": {n: {} for n in nets}}
    sel = selection()
    lines, groups = [], {}
    for n in S["networks"]:
        st = stage_of(n, sel)
        pf, inp = f"{BOARD}/models/{n}/{st}", f"{BOARD}/models/{n}/held.bin"
        nops = len(json.load(open(f"{A}/builds/{n}/{st}.names.json"))["ops"])
        lines.append(f"model {n} run 0 0 {pf} {inp}")
        groups[n] = {"groups": [[0, nops + 1]]}
        if correct(n, "htp", sel):
            lines.append(f"model {n}@H hrun {pf} {inp}")
            groups[f"{n}@H"] = {"groups": [[0, nops + 1]]}
        if selected(n, sel) == "aocl":
            lines.append(f"model {n}@G grun {pf} {inp}")
            groups[f"{n}@G"] = {"groups": [[0, nops + 1]]}
    os.makedirs(f"{A}/walker", exist_ok=True)
    open(f"{A}/walker/{fam}.models", "w").write("\n".join(lines) + "\n")
    json.dump(groups, open(f"{A}/walker/{fam}.groups.json", "w"), indent=1)


def mk_table(fam, sched, out=None, epochs=1, warm=0):
    S = json.load(open(f"{A}/specs/{fam}.json"))
    groups = json.load(open(f"{A}/walker/{fam}.groups.json"))
    nodes = {n: n for n in S["networks"]}
    out = out or f"{A}/walker/{fam}.table"
    ents = vt.sched_to_table(sched, f"{A}/specs/{fam}.json", groups, nodes, out, epochs, warm,
                             comment=f"A9 XPU-RT CP-SAT warm-best schedule {os.path.basename(sched)}")
    edges = S.get("edges") or []
    if edges:      # cross-network edge from -> to: instance k of `to` waits for instance k of `from` (same epoch)
        last = {(e.node, e.inst): e.id for e in ents}
        for e in ents:
            if e.group == 0:
                for ed in edges:
                    if ed["to"] == e.node and (ed["from"], e.inst) in last:
                        e.preds.append((last[(ed["from"], e.inst)], 0))
        nl = [(n, n, S["networks"][n].get("period") or 0.0,
               S["networks"][n].get("window_duration") or S["networks"][n].get("period") or S["hyperperiod_ms"]) for n in S["networks"]]
        mt.write_table(out, S["hyperperiod_ms"], epochs, warm, 0.0, nl, len({e.job for e in ents}), ents,
                       comment=f"A9 XPU-RT schedule {os.path.basename(sched)} + edges {edges}")
    # A12: warm-up table run first in the same walker process (one job per network on its scheduled first harts,
    # back to back, no gates), as the A10 arm and the ROS 2 harnesses (one warm-up inference before t0)
    first = {}
    for e in ents:
        if e.inst == 0 and e.group == 0:
            first[e.node] = e.cpus
    wents = []
    for j, n in enumerate(S["networks"]):
        gr = groups[vt.resolve(groups, n, vt.hart_kind(first[n][0]))]["groups"]
        wents += mt.chain_entries(n, gr, first[n], job_base=j, eid_base=len(wents), root_gate=False)
    nl = [(n, n, S["networks"][n].get("period") or 0.0, S["networks"][n].get("window_duration") or S["networks"][n].get("period") or S["hyperperiod_ms"]) for n in S["networks"]]
    mt.write_table(out.replace(".table", ".warm"), 0.0, 1, 0, 0.0, nl, len(S["networks"]), wents, comment=f"A12 warm-up {fam}")
    return out


def prof(net, kind, w):
    P = json.load(open(f"{A}/profile/{PROFILE}"))
    v = P.get(net, {}).get(kind, {}).get(str(w))
    return sum(v) if v else None


def mk_tuned(fam):
    """A6 rule on the selected backends: htp / aocl nodes on their shared device (proxy thread unpinned); CPU nodes by
    the A6 placement over (A78C, A55) x width (1, 2, 4), isolated network time = the walker group profile."""
    S = json.load(open(f"{A}/specs/{fam}.json"))
    nets = S["networks"]
    sel = selection()
    place, toks = {}, {}
    cpu_nets = []
    for n in nets:
        c = selected(n, sel)
        if c in ("htp", "aocl"):
            be = "qnn" if (c == "htp" and n == "viplanner" and os.environ.get("A9_VIPL_QNN")) else c   # A20: our q8 htp ViPlanner (Q277 QAIRT unit superseded)
            place[n] = dict(backend=be, cores=[], width=1, how="shared device", preferred=be)
        else:
            cpu_nets.append(n)
    KB = {"B": 0, "L": 4}
    cand = {n: {(k, w): prof(n, k, w) for k in "BL" for w in (1, 2, 4)} for n in cpu_nets}
    pref = {n: min((c for c in cand[n] if cand[n][c] is not None), key=lambda c: (cand[n][c], c[1], "BL".index(c[0])))
            for n in cpu_nets}
    used, blocks = set(), {}

    def free_block(k, w):
        for f in range(KB[k], KB[k] + 4, w):
            if all(c not in used for c in range(f, f + w)):
                return f
        return None
    for n in sorted(cpu_nets, key=lambda n: -cand[n][pref[n]]):
        k, w = pref[n]
        how, first = "preferred", free_block(k, w)
        while first is None and w > 1:
            w //= 2
            first, how = free_block(k, w), "halved width"
        if first is None:
            ok = [(c, cand[n][c]) for c in cand[n] if c[0] != k and cand[n][c] is not None and free_block(*c) is not None]
            if ok:
                (k, w), _ = min(ok, key=lambda x: (x[1], x[0][1]))
                first, how = free_block(k, w), "other kind"
        if first is None:
            k, w = pref[n]
            load = lambda f: sum(pt for (bk, bf, bw), pt in blocks.items() if set(range(bf, bf + bw)) & set(range(f, f + w)))
            first, how = min(range(KB[k], KB[k] + 4, w), key=load), "shared (no free core)"
        used.update(range(first, first + w))
        blocks[(k, first, w)] = blocks.get((k, first, w), 0.0) + cand[n][pref[n]]
        place[n] = dict(backend="neon", kind=k, cores=list(range(first, first + w)), width=w, how=how,
                        preferred=f"{pref[n][0]}x{pref[n][1]}", preferred_ms=round(cand[n][pref[n]], 4),
                        placed_ms=round(cand[n][(k, w)], 4))
    for n, v in nets.items():
        p = place[n]
        per = int(round(v["period"] * 1000)) if v.get("period") else 0
        inst = v.get("num_instances", 1) if v.get("period") else v.get("num_instances", 1) or 1
        cpu = p["cores"][0] if p["cores"] else -1
        toks[n] = f"{n}:{p['backend']}:{cpu}:{per}:{inst}:{p['width']}"
    s = ",".join(toks[n] for n in nets)
    json.dump(dict(nets=s, place=place), open(f"{A}/specs/{fam}.tuned_place.json", "w"), indent=1)
    return s


def mk_default(fam):
    nets = json.load(open(f"{A}/specs/{fam}.json"))["networks"]
    toks = []
    for n, v in nets.items():
        per = int(round(v["period"] * 1000)) if v.get("period") else 0
        toks.append(f"{n}:neon:-1:{per}:{v.get('num_instances', 1) or 1}:1")
    return ",".join(toks)


if __name__ == "__main__":
    cmd, fam = sys.argv[1], sys.argv[2]
    if cmd == "spec":
        mk_spec(fam)
    elif cmd == "models":
        mk_models(fam)
    elif cmd == "table":
        print(mk_table(fam, sys.argv[3]))
    elif cmd == "tuned":
        print(mk_tuned(fam))
    elif cmd == "default":
        print(mk_default(fam))
