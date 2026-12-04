#!/usr/bin/env python3
"""vq-rt-gantt mode tables of the combined workload (2026-12-02).

Periodic modes (one 100 ms frame each, XPU-RT CP-SAT, solve.sh): E2 easy trail (R2 perception), V vegetation (+ support net),
G gap (+ split MPC). Language-event tables are composites of F CP-SAT frames (E2 frames while the ASR runs, then E5 frames =
the light rung R5 while the parser runs) with the event chain added on top:
  ASR (whisper tiny.en, A78C x4 team, released at 0) -> parser calls (q0 x 4 + qh each; NPU) -> grounding (CLIPSeg@160 pass)
The parser / grounding jobs are inserted into the NPU list at the earliest position where a list simulation (work-conserving,
root gates, preds; durations = in-walker p50 x 1.05) still meets every student deadline (20 ms) and every perception frame
(ViPlanner end <= frame end); a job never splits a run of op-range groups of the same model (shared arena). The periodic
part keeps the CP-SAT placement and order; inserted jobs only delay it within those deadlines.
  LP  proactive: F frames from the end-of-utterance detection: ASR, parser right after it, grounding (one table)
  LA  reactive: E2 frames with the ASR only (FA frames = ASR p90 rounded up to the frame)
  LR  reactive: E5 frames with the parser + grounding from t = 0 (entered at the first boundary after the text)
  gen_rt.py [CALLS] -> tabs/rt/{E2,V,G,LP,LA,LR}.table + tabs/rt/plan.json"""
import collections, json, math, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xw_table as xt  # noqa: E402
from common import W, UNITS, B4  # noqa: E402

CALLS = int(sys.argv[1]) if len(sys.argv) > 1 else 6
P = json.load(open(f"{W}/results/prof_groups_p12.json"))
H = 100.0
ASR_P50, ASR_P90 = P["asr"][0], 549.9
SLACK = 1.05
OUT = f"{W}/tabs/rt"
os.makedirs(OUT, exist_ok=True)
BASE = {m: xt.read_table(f"{W}/solve/{m}/cpsat.table") for m in ("E2", "E5", "V", "G")}
for m in ("E2", "V", "G"):
    shutil.copy(f"{W}/solve/{m}/cpsat.table", f"{OUT}/{m}.table")


def composite(frames):
    """replicate base frames (list of mode names); returns nodes, ents (xt.Entry), node->model"""
    nodes, model, ents, jobs = {}, {}, [], {}
    cnt = collections.Counter()           # frames seen per node
    where = []                            # per frame: (node, local inst, group) -> new id
    for f, b in enumerate(frames):
        T = BASE[b]
        ninst = collections.Counter()
        for e in T["ents"]:
            ninst[e["node"]] = max(ninst[e["node"]], e["inst"] + 1)
        loc, idmap = {}, {}
        for e in T["ents"]:
            idmap[e["id"]] = len(ents) + len(idmap)
        for e in T["ents"]:
            n = T["nodes"][e["node"]]
            nm = n["name"]
            per = n["period_ms"] or H
            nodes[nm] = (nm, n["model"], per, n["deadline_ms"])
            inst = e["inst"] + cnt[nm] * ninst[e["node"]]
            jobs.setdefault((nm, inst), len(jobs))
            pr = []
            for p, o in e["preds"]:
                if o == 0:
                    pr.append((idmap[p], 0))
                else:
                    pe = T["ents"][p]
                    key = (T["nodes"][pe["node"]]["name"], pe["inst"], pe["group"])
                    if f > 0 and key in where[f - 1]:
                        pr.append((where[f - 1][key], 0))
            nid = idmap[e["id"]]
            loc[(nm, e["inst"], e["group"])] = nid
            ents.append(xt.Entry(id=nid, node=nm, inst=inst, group=e["group"], job=jobs[(nm, inst)], u0=e["u0"], u1=e["u1"],
                                 start=e["start"] + f * H, dur=e["dur"], rem=e["rem"], rel=e["rel"] + f * H, dl=e["dl"] + f * H,
                                 root=bool(e["root"]), cpus=list(e["cpus"]), preds=pr))
        for nm in {T["nodes"][e["node"]]["name"] for e in T["ents"]}:
            cnt[nm] += 1
        where.append(loc)
    return nodes, ents, jobs


def npu_sim(seq, byid, extra_end):
    """work-conserving list simulation of the NPU list seq; returns {id: (start, end)}"""
    t, out = 0.0, {}
    for i in seq:
        e = byid[i]
        s = t
        if e.root:
            s = max(s, e.start)
        for p, o in e.preds:
            if o == 0:
                pe = out.get(p, extra_end.get(p))
                if pe is not None:
                    s = max(s, pe[1])
        d = e.dur * SLACK
        out[i] = (s, s + d)
        t = s + d
    return out


def feasible(sim, byid, last_vipl):
    for i, (s, en) in sim.items():
        e = byid[i]
        if e.node == "stu" and en > e.dl + 1e-6:
            return False
        if i in last_vipl and en > e.dl + 1e-6:
            return False
    return True


def insert_chain(ents, chain, t0_pred):
    """chain: list of new Entries (NPU, in order, each pred on the previous; the first on t0_pred id or none)"""
    byid = {e.id: e for e in ents}
    other = {e.id: (e.start, e.start + e.dur) for e in ents if 16 not in e.cpus}
    seq = [e.id for e in sorted((e for e in ents if 16 in e.cpus), key=lambda x: (x.start, x.id))]
    last_vipl = {e.id for e in ents if e.node == "vipl" and e.group == max(x.group for x in ents if x.node == "vipl")}
    groups_of = collections.defaultdict(set)
    for e in ents:
        groups_of[(e.node, e.inst)].add(e.group)
    model = lambda e: e.node if e.node not in ("gnd",) else "clips"
    for c in chain:
        ents.append(c); byid[c.id] = c
        best = None
        base = npu_sim(seq, byid, other)
        # earliest candidate: the first list position whose entry starts after the chain predecessor can end
        pe = None
        for p, o in c.preds:
            pe = max(pe or 0.0, (base.get(p) or other.get(p))[1])
        k0 = 0
        while k0 < len(seq) and base[seq[k0]][1] <= (pe or 0.0) - 25.0:
            k0 += 1
        for p, o in c.preds:                    # never before a predecessor that is itself in the NPU list
            if p in seq:
                k0 = max(k0, seq.index(p) + 1)
        for k in range(k0, len(seq) + 1):
            if k < len(seq):
                nx = byid[seq[k]]
                if nx.group > 0 and model(nx) == model(c):
                    continue                    # never inside a run of groups of the same model
            trial = seq[:k] + [c.id] + seq[k:]
            sim = npu_sim(trial, byid, other)
            if feasible(sim, byid, last_vipl):
                best = (sim[c.id][0], k, trial, sim)
                break
        if best is None:
            raise SystemExit(f"no feasible slot for {c.node} {c.inst}")
        seq = best[2]
    sim = npu_sim(seq, byid, other)
    for i, (s, en) in sim.items():
        byid[i].start = s
    return sim


def lang(name, frames, asr, calls, comment):
    nodes, ents, jobs = composite(frames)
    HE = len(frames) * H
    for k in list(nodes):
        n = nodes[k]
        nodes[k] = (n[0], n[1], n[2], n[3])
    chain_first_pred = []
    nid = len(ents)
    if asr:
        a = xt.Entry(id=nid, node="asr", inst=0, group=0, job=len(jobs), u0=0, u1=1, start=0.0, dur=ASR_P50, rem=ASR_P50, rel=0.0,
                     dl=HE, root=True, cpus=list(B4), preds=[])
        ents.append(a); jobs[("asr", 0)] = len(jobs); nodes["asr"] = ("asr", "asr", HE, HE)
        chain_first_pred = [(a.id, 0)]
        nid += 1
    chain, prev = [], None
    if calls:
        nodes["q"] = ("q", "q0@H", HE, HE); nodes["qh"] = ("qh", "qh@H", HE, HE)
        for c in range(calls):
            for k, (nd, md) in enumerate([("q", "q0")] * 4 + [("qh", "qh")]):
                inst = c * 4 + k if nd == "q" else c
                jobs[(nd, inst)] = len(jobs)
                pr = [(prev, 0)] if prev is not None else list(chain_first_pred)
                e = xt.Entry(id=nid, node=nd, inst=inst, group=0, job=jobs[(nd, inst)], u0=0, u1=UNITS[md], start=0.0,
                             dur=P[md][0], rem=P[md][0], rel=0.0, dl=HE, root=(prev is None and not chain_first_pred), cpus=[16], preds=pr)
                chain.append(e); prev = nid; nid += 1
        nodes["gnd"] = ("gnd", "clips@H", HE, HE)
        jobs[("gnd", 0)] = len(jobs)
        chain.append(xt.Entry(id=nid, node="gnd", inst=0, group=0, job=jobs[("gnd", 0)], u0=0, u1=UNITS["clips"], start=0.0,
                              dur=sum(P["clips"]), rem=sum(P["clips"]), rel=0.0, dl=HE, root=False, cpus=[16], preds=[(prev, 0)]))
        nid += 1
    sim = insert_chain(ents, chain, None) if chain else None
    # every chain node's first job waits for the previous epoch's last of the same node is implicit (one epoch per event)
    xt.write_table(f"{OUT}/{name}.table", HE, 1, 0, 0.0, list(nodes.values()), len(jobs), ents, comment=comment)
    info = {"frames": frames, "H_ms": HE}
    if asr:
        info["asr_planned_end_ms"] = ASR_P50
    if chain:
        info["parser_planned_start_ms"] = round(sim[chain[0].id][0], 2)
        info["parser_planned_end_ms"] = round(sim[chain[-2].id][1], 2)
        info["grounding_planned_end_ms"] = round(sim[chain[-1].id][1], 2)
    return info


plan = {"calls": CALLS, "asr_p50_ms": ASR_P50, "asr_p90_ms": ASR_P90}
FA = math.ceil(ASR_P90 / H)
fa_lp = int(ASR_P50 // H)               # LP: frames fully inside the planned ASR run keep R2, then R5
NLP = 13
plan["LP"] = lang("LP", ["E2"] * fa_lp + ["E5"] * (NLP - fa_lp), True, CALLS,
                  "vq-rt-gantt LP (proactive language event): ASR -> parser -> grounding in one table; R2 frames during the ASR, R5 after")
plan["LA"] = lang("LA", ["E2"] * FA, True, 0, "vq-rt-gantt LA (reactive): E2 frames + the ASR")
plan["LR"] = lang("LR", ["E5"] * 8, False, CALLS, "vq-rt-gantt LR (reactive): R5 frames + parser + grounding from t = 0")
json.dump(plan, open(f"{OUT}/plan.json", "w"), indent=1)
print(json.dumps(plan, indent=1))
