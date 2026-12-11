"""vq-power-budget: the voice-command composite tables (generalised from vq-rt-gantt gen_rt.py, 2026-12-02).

A command table is a run of solved base frames (mode tables of any period; offsets accumulate) with the command chain
added: ASR (whisper tiny.en, A78C x4 team, released at 0) -> parser calls (q0 x 4 + qh each, NPU) -> grounding (one
CLIPSeg@160 pass). Chain jobs are inserted into the NPU list at the earliest position where a work-conserving list
simulation (durations = in-walker p50 x 1.05) still meets every student deadline and every perception frame end; a job
never splits a run of op-range groups of the same model. New here: STRETCH g (ms): parser call c > 0 is gated (a root
entry) at the planned end of the ASR + c x (call time + g), which spreads the parser's NPU energy over a longer window
(lower mean power, longer command latency); g = 0 is vq-rt-gantt's chain."""
import collections
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import xw_table as xt  # noqa: E402

GW = "/scratch2/dima/vq_rt_gantt"
P = json.load(open(f"{GW}/results/prof_groups_p12.json"))
ASR_P50 = P["asr"][0]
SLACK = 1.05
B4 = [0, 1, 2, 3]
UNITS = {"q0": 178, "qh": 22, "clips": 380}
CALL_MS = 4 * P["q0"][0] + P["qh"][0]


def composite(frames):
    """frames: list of xt tables (read_table dicts); replicated back to back -> nodes, ents, jobs, H"""
    nodes, ents, jobs = {}, [], {}
    cnt = collections.Counter()
    where = []
    off = 0.0
    for f, T in enumerate(frames):
        H = T["hyper_ms"]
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
            if nm in nodes and nodes[nm][2] != per:
                raise SystemExit(f"composite: node {nm} with periods {nodes[nm][2]} and {per}")
            nodes[nm] = (nm, n["model"], per, n["deadline_ms"])
            inst = e["inst"] + cnt[nm]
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
                                 start=e["start"] + off, dur=e["dur"], rem=e["rem"], rel=e["rel"] + off, dl=e["dl"] + off,
                                 root=bool(e["root"]), cpus=list(e["cpus"]), preds=pr))
        for nm in {T["nodes"][e["node"]]["name"] for e in T["ents"]}:
            k = [e["node"] for e in T["ents"] if T["nodes"][e["node"]]["name"] == nm][0]
            cnt[nm] += ninst[k]
        where.append(loc)
        off += H
    return nodes, ents, jobs, off


def npu_sim(seq, byid, extra_end):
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


def insert_chain(ents, chain):
    byid = {e.id: e for e in ents}
    other = {e.id: (e.start, e.start + e.dur) for e in ents if 16 not in e.cpus}
    seq = [e.id for e in sorted((e for e in ents if 16 in e.cpus), key=lambda x: (x.start, x.id))]
    vg = [x.group for x in ents if x.node == "vipl"]
    last_vipl = {e.id for e in ents if e.node == "vipl" and e.group == max(vg)} if vg else set()
    model = lambda e: e.node if e.node not in ("gnd",) else "clips"
    for c in chain:
        ents.append(c); byid[c.id] = c
        base = npu_sim(seq, byid, other)
        pe = c.start if c.root else 0.0
        for p, o in c.preds:
            pe = max(pe, (base.get(p) or other.get(p))[1])
        k0 = 0
        while k0 < len(seq) and base[seq[k0]][1] <= pe - 25.0:
            k0 += 1
        for p, o in c.preds:
            if p in seq:
                k0 = max(k0, seq.index(p) + 1)
        best = None
        for k in range(k0, len(seq) + 1):
            if k < len(seq):
                nx = byid[seq[k]]
                if nx.group > 0 and model(nx) == model(c):
                    continue
            trial = seq[:k] + [c.id] + seq[k:]
            sim = npu_sim(trial, byid, other)
            if feasible(sim, byid, last_vipl):
                best = (k, trial)
                break
        if best is None:
            return None
        seq = best[1]
    sim = npu_sim(seq, byid, other)
    for i, (s, en) in sim.items():
        byid[i].start = s
    return sim


def command_table(out, frames_asr, frames_parse, calls=6, stretch=0.0, comment="", asr=True):
    """frames_asr: base tables (xt dicts) covering the ASR; frames_parse: the tables repeated after it until the chain
    fits (at most 80 frames). asr=False leaves the ASR out (the parser starts at 0; calibration of the parts).
    Returns info (H, planned ASR / parser / grounding ends) or None if nothing fits."""
    for extra in range(1, 81):
        frames = list(frames_asr) + [frames_parse] * extra
        nodes, ents, jobs, HE = composite(frames)
        nid = len(ents)
        t_asr = ASR_P50 if asr else 0.0
        chain, prev = [], None
        if asr:
            a = xt.Entry(id=nid, node="asr", inst=0, group=0, job=len(jobs), u0=0, u1=1, start=0.0, dur=ASR_P50, rem=ASR_P50,
                         rel=0.0, dl=HE, root=True, cpus=list(B4), preds=[])
            ents.append(a); jobs[("asr", 0)] = len(jobs); nodes["asr"] = ("asr", "asr", HE, HE)
            nid += 1
            prev = a.id
        nodes["q"] = ("q", "q0@H", HE, HE); nodes["qh"] = ("qh", "qh@H", HE, HE)
        for c in range(calls):
            for k, (nd, md) in enumerate([("q", "q0")] * 4 + [("qh", "qh")]):
                inst = c * 4 + k if nd == "q" else c
                jobs[(nd, inst)] = len(jobs)
                gate = t_asr + c * (CALL_MS + stretch) if (stretch > 0 and c > 0 and k == 0) else None
                if prev is None and gate is None:
                    gate = 0.0                      # no ASR: the first call is a root at 0
                e = xt.Entry(id=nid, node=nd, inst=inst, group=0, job=jobs[(nd, inst)], u0=0, u1=UNITS[md],
                             start=gate or 0.0, dur=P[md][0], rem=P[md][0], rel=gate or 0.0, dl=HE, root=gate is not None,
                             cpus=[16], preds=[(prev, 0)] if prev is not None else [])
                chain.append(e); prev = nid; nid += 1
        if not calls:
            nodes.pop("q"); nodes.pop("qh")
        nodes["gnd"] = ("gnd", "clips@H", HE, HE)
        jobs[("gnd", 0)] = len(jobs)
        chain.append(xt.Entry(id=nid, node="gnd", inst=0, group=0, job=jobs[("gnd", 0)], u0=0, u1=UNITS["clips"], start=0.0,
                              dur=sum(P["clips"]), rem=sum(P["clips"]), rel=0.0, dl=HE, root=prev is None, cpus=[16],
                              preds=[(prev, 0)] if prev is not None else []))
        sim = insert_chain(ents, chain)
        if sim is None or sim[chain[-1].id][1] > HE:
            continue
        xt.write_table(out, HE, 1, 0, 0.0, list(nodes.values()), len(jobs), ents, comment=comment)
        return {"H_ms": HE, "frames": len(frames), "asr_planned_end_ms": t_asr,
                "parser_planned_start_ms": round(sim[chain[0].id][0], 2),
                "parser_planned_end_ms": round(sim[chain[-2 if calls else -1].id][1], 2),
                "grounding_planned_end_ms": round(sim[chain[-1].id][1], 2), "stretch_ms": stretch}
    return None
