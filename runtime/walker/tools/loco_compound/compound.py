"""loco-compound (2026-12-02, PRELIMINARY): voice-command composite tables on compound-mode (X) frames, with the 0.91
utilisation cap applied per frame, and the planned metrics / modelled power of every walker table of the study.

Command composite (generalised from vq_power_budget/composite.py, itself from vq-rt-gantt gen_rt.py): solved base frames
replicated back to back; the ASR (whisper tiny.en, a team entry on the A78C x4, released at 0) -> 6 parser calls (q0 x 4 +
qh each, NPU; the vq-rt-gantt cost replay) -> grounding (R0 frames: one CLIPSeg@352 pass as its 31 op-range groups; R2 /
R3 / R5 frames: one CLIPSeg@160 pass, as vq-rt-gantt). Chain jobs go into the NPU list at the earliest position where a
work-conserving list simulation (durations = in-walker p50 x 1.05) still meets every deadline of the base frames' NPU jobs
(student, perception, support net) and never splits a run of op-range groups of one model; CAP (new): with cap = 0.91,
also every frame window's modelled NPU busy (p50 durations at their simulated starts) stays within cap x frame length
(the utilisation cap of xpu-rt/util_cap.py, per base-frame hyperperiod). The cap-aware insertion is the parser stretch of
vq-power-budget made implicit: the chain takes exactly the NPU slack the cap leaves in each frame.

A78C: the walker runs the ASR synchronously on its team (harts 0-3, whisper_full at SCHED_OTHER; xw_interp run_asr), so
an ASR beside split-MPC frames (v4m3@S, also a B0-3 team entry) blocks the MPC entries until it returns: modelled
(mpc_outage) with the walker's stale-drop shedding (an entry that would start after its deadline is dropped).

  compound.py is a module (gen_plan.py)."""
import collections
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "vq_power_budget"))
import xw_table as xt  # noqa: E402
import composite as PC  # noqa: E402  (vq-power-budget: composite(), the base-frame replication)

W = "/scratch2/dima/loco_compound/board"
GW = "/scratch2/dima/vq_rt_gantt"
P12 = json.load(open(f"{GW}/results/prof_groups_p12.json"))
PROF_X = json.load(open(f"{W}/solve/prof_X.json"))
GROUPS = json.load(open(f"{W}/solve/groups.json"))
ASR_P50, ASR_P90 = P12["asr"][0], 549.9          # vq-rt-gantt: in-walker p50; p90 from the LA / LR calibration
SLACK = 1.05
B4, NPU, GPU = [0, 1, 2, 3], 16, 18
UNITS = {"q0": 178, "qh": 22, "clips": 380}
CALLS = 6
CLIP_G = PROF_X["clip"]["H"]["1"]
CLIP_R = GROUPS["clip@H"]["groups"]
FIT = json.load(open("/scratch2/dima/power_budget/results/power_model_fit.json"))
TH = FIT["theta"]
EN = dict(FIT["measured_energy_mJ"])
EN.update({"vipl": TH["E_vipl"], "mpcS": TH["E_mpcS"], "mpcG": TH["E_mpcG"], "asr": TH["E_asr"], "q0": TH["E_q0"],
           "qh": TH["E_q0"] * FIT["qh_over_q0"], "map": 0.0, "vad": 0.0})
KEY = {"v4m3@S": "mpcS", "v4m3@G": "mpcG", "q0@H": "q0", "qh@H": "qh", "clips@H": "clips", "clip@H": "clip"}
NPU_KEYS = {"stu", "da2", "da2m", "da2s", "clip", "clips", "sup", "supb", "vipl", "q0", "qh"}
COMP = {"stu": "student", "da2": "perception", "da2m": "perception", "da2s": "perception", "clips": "perception",
        "clip": "perception", "vipl": "perception", "sup": "support net", "mpcS": "MPC", "mpcG": "MPC", "asr": "command",
        "q0": "command", "qh": "command", "map": "services", "vad": "services"}
CHAIN_NODES = ("asr", "q", "qh", "gnd")
CAPWIN = 100.0                                   # cap window: the 100 ms perception frame (also for 200 / 500 ms tables)


# ---------------------------------------------------------------------------------------------- power
def table_power(T):
    """modelled W above idle of a walker table dict (vq-power-budget fit: per-job energies x jobs / period + NPU static)"""
    seen, comp, npu = set(), {}, False
    for e in T["ents"]:
        n = T["nodes"][e["node"]]
        k = (e["node"], e["inst"])
        if k in seen:
            continue
        seen.add(k)
        key = KEY.get(n["model"], n["model"].split("@")[0])
        c = "command" if n["name"] in CHAIN_NODES else COMP[key]
        comp[c] = comp.get(c, 0.0) + EN[key] / T["hyper_ms"]
        npu |= key in NPU_KEYS
    if npu:
        comp["NPU static"] = TH["S_htp"]
    return round(sum(comp.values()), 3), {k: round(v, 3) for k, v in comp.items()}


# ---------------------------------------------------------------------------------------------- metrics
def _devs(e, model):
    """machines an entry occupies: split MPC (model @S) = the A78C x4 + the GPU"""
    if model.endswith("@S"):
        return ["A78C"] + ["GPU"]
    out = set()
    for h in e["cpus"]:
        out.add("NPU" if h == NPU else "GPU" if h == GPU else "A78C" if h < 4 else f"A55 {h}")
    return sorted(out)


def metrics(T, frame_ms=None, sim=None, asr_window=None, base_ms=None):
    """planned metrics of a walker table (dict of xt.read_table, or the composite's entries with sim placements):
    per-frame utilisation per machine (A78C = one team: busy of any of harts 0-3; NPU from the sim if given), the
    whole-table means, and planned responses: perception (frame start -> ViPlanner end, per frame), support net, student,
    MPC (release -> end)."""
    H = T["hyper_ms"]
    F = frame_ms or H
    FB = base_ms or F
    nf = max(1, int(math.ceil(H / F - 1e-9)))
    busy = collections.defaultdict(lambda: [0.0] * nf)
    tot = collections.defaultdict(float)
    resp = collections.defaultdict(list)
    lastg = {}
    for e in T["ents"]:
        lastg[(e["node"], e["inst"])] = max(lastg.get((e["node"], e["inst"]), -1), e["group"])
    for e in T["ents"]:
        n = T["nodes"][e["node"]]
        s, d = (sim[e["id"]][0], e["dur"]) if sim and e["id"] in sim else (e["start"], e["dur"])
        if n["name"] == "asr" and asr_window:
            s, d = asr_window
        for dev in _devs(e, n["model"]):
            tot[dev] += d
            t0, t1 = s, s + d
            k = int(t0 // F)
            while t0 < t1 - 1e-9 and k < nf:
                w1 = (k + 1) * F
                busy[dev][k] += min(t1, w1) - t0
                t0, k = w1, k + 1
        if e["group"] == lastg[(e["node"], e["inst"])]:
            end = (sim[e["id"]][1] if sim and e["id"] in sim else s + d)
            nm = n["name"]
            if nm == "vipl":
                resp["perception"].append(end - e["rel"] if n["period_ms"] else end - math.floor(s / FB) * FB)
            elif nm in ("sup", "stu", "mpc", "mpcg"):
                resp[nm].append(end - e["rel"] if n["period_ms"] else end - math.floor(s / FB) * FB)
    U = {d: {"frame_max": round(max(v) / F, 3), "mean": round(tot[d] / H, 3)} for d, v in busy.items()}
    R = {}
    for k, v in resp.items():
        v = sorted(v)
        R[k] = {"p50": round(v[len(v) // 2], 2), "max": round(v[-1], 2), "n": len(v)}
    return {"util": U, "resp": R}


# ---------------------------------------------------------------------------------------------- list simulation
def _sim_from(seq, k, c, byid, base, other, chainend):
    """simulate seq[:k] + [c] + seq[k:] from base (prefix unchanged); returns {id: (s, e)} of the entries whose placement
    differs from base (incl. c), stopping once the schedule re-joins base"""
    t = base[seq[k - 1]][1] if k > 0 else 0.0
    out = {}
    for j, i in enumerate([c.id] + seq[k:]):
        e = byid[i]
        s = t
        if e.root:
            s = max(s, e.start)
        for p, o in e.preds:
            if o == 0:
                pe = out.get(p) or base.get(p) or other.get(p) or chainend.get(p)
                if pe is not None:
                    s = max(s, pe[1])
        en = s + e.dur * SLACK
        if j > 0 and abs(s - base[i][0]) < 1e-9:
            break
        out[i] = (s, en)
        t = en
    return out


def _sim_all(seq, byid, other):
    t, out = 0.0, {}
    for i in seq:
        e = byid[i]
        s = t
        if e.root:
            s = max(s, e.start)
        for p, o in e.preds:
            if o == 0:
                pe = out.get(p) or other.get(p)
                if pe is not None:
                    s = max(s, pe[1])
        out[i] = (s, s + e.dur * SLACK)
        t = out[i][1]
    return out


def _wbusy(pl, byid, F):
    """{window: busy ms} of placements pl (p50 durations at the simulated starts)"""
    b = collections.defaultdict(float)
    for i, (s, _) in pl.items():
        t0, t1 = s, s + byid[i].dur
        k = int(t0 // F)
        while t0 < t1 - 1e-9:
            w1 = (k + 1) * F
            b[k] += min(t1, w1) - t0
            t0, k = w1, k + 1
    return b


def insert_chain(ents, chain, F, cap=None):
    """insert the chain jobs (in order) into the NPU list; cap: per-frame-window NPU busy limit (fraction) or None"""
    byid = {e.id: e for e in ents}
    other = {e.id: (e.start, e.start + e.dur) for e in ents if NPU not in e.cpus}
    seq = [e.id for e in sorted((e for e in ents if NPU in e.cpus), key=lambda x: (x.start, x.id))]
    base = _sim_all(seq, byid, other)
    model = lambda e: "clip" if e.node == "gnd" and e.u1 > UNITS["clips"] else ("clips" if e.node == "gnd" else e.node)
    chain_ids = {c.id for c in chain}
    chainend = {}
    wb = _wbusy(base, byid, F)
    for c in chain:
        byid[c.id] = c
        pe = c.start if c.root else 0.0
        for p, o in c.preds:
            q = base.get(p) or other.get(p) or chainend.get(p)
            pe = max(pe, q[1])
        k0 = 0
        while k0 < len(seq) and base[seq[k0]][1] <= pe - 25.0:
            k0 += 1
        for p, o in c.preds:
            if p in base:
                k0 = max(k0, seq.index(p) + 1)
        best = None
        for k in range(k0, len(seq) + 1):
            if k < len(seq):
                nx = byid[seq[k]]
                if nx.group > 0 and model(nx) == model(c):
                    continue
            ch = _sim_from(seq, k, c, byid, base, other, chainend)
            ok = all(en <= byid[i].dl + 1e-6 for i, (s, en) in ch.items() if i not in chain_ids)
            if ok and cap is not None:
                old = _wbusy({i: base[i] for i in ch if i in base}, byid, F)
                new = _wbusy(ch, byid, F)
                ok = all(wb.get(w, 0.0) - old.get(w, 0.0) + new.get(w, 0.0) <= cap * F + 1e-6 for w in set(old) | set(new))
            if ok:
                best = (k, ch)
                break
        if best is None:
            return None
        k, ch = best
        if cap is not None:
            for w, v in _wbusy({i: base[i] for i in ch if i in base}, byid, F).items():
                wb[w] -= v
            for w, v in _wbusy(ch, byid, F).items():
                wb[w] += v
        seq = seq[:k] + [c.id] + seq[k:]
        base.update(ch)
        chainend[c.id] = ch[c.id]
    for i in seq:
        byid[i].start = base[i][0]
    return base


# ---------------------------------------------------------------------------------------------- command tables
def _chain(nid, jobs, nodes, HE, first_pred, grounding):
    chain, prev = [], first_pred
    nodes["q"] = ("q", "q0@H", HE, HE)
    nodes["qh"] = ("qh", "qh@H", HE, HE)
    for c in range(CALLS):
        for k, (nd, md) in enumerate([("q", "q0")] * 4 + [("qh", "qh")]):
            inst = c * 4 + k if nd == "q" else c
            jobs[(nd, inst)] = len(jobs)
            chain.append(xt.Entry(id=nid, node=nd, inst=inst, group=0, job=jobs[(nd, inst)], u0=0, u1=UNITS[md], start=0.0,
                                  dur=P12[md][0], rem=P12[md][0], rel=0.0, dl=HE, root=prev is None,
                                  cpus=[NPU], preds=[] if prev is None else [(prev, 0)]))
            prev = nid; nid += 1
    jobs[("gnd", 0)] = len(jobs)
    if grounding == "clip":       # CLIPSeg@352: its 31 op-range groups
        nodes["gnd"] = ("gnd", "clip@H", HE, HE)
        rem = sum(CLIP_G)
        for g, ((u0, u1), d) in enumerate(zip(CLIP_R, CLIP_G)):
            chain.append(xt.Entry(id=nid, node="gnd", inst=0, group=g, job=jobs[("gnd", 0)], u0=u0, u1=u1, start=0.0, dur=d,
                                  rem=rem, rel=0.0, dl=HE, root=False, cpus=[NPU], preds=[(prev, 0)]))
            rem -= d; prev = nid; nid += 1
    else:                         # CLIPSeg@160, one pass (vq-rt-gantt)
        nodes["gnd"] = ("gnd", "clips@H", HE, HE)
        d = sum(P12["clips"])
        chain.append(xt.Entry(id=nid, node="gnd", inst=0, group=0, job=jobs[("gnd", 0)], u0=0, u1=UNITS["clips"], start=0.0,
                              dur=d, rem=d, rel=0.0, dl=HE, root=False, cpus=[NPU], preds=[(prev, 0)]))
        nid += 1
    return chain


def _build(frames, asr, parser, grounding, cap, F):
    nodes, ents, jobs, HE = PC.composite(frames)
    nid = len(ents)
    first = None
    if asr:
        a = xt.Entry(id=nid, node="asr", inst=0, group=0, job=len(jobs), u0=0, u1=1, start=0.0, dur=ASR_P50, rem=ASR_P50,
                     rel=0.0, dl=HE, root=True, cpus=list(B4), preds=[])
        ents.append(a); jobs[("asr", 0)] = len(jobs); nodes["asr"] = ("asr", "asr", HE, HE)
        nid += 1
        first = a.id
    sim, chain = None, []
    if parser:
        chain = _chain(nid, jobs, nodes, HE, first, grounding)
        if first is None:          # parse table (reactive): the first call released at the table start
            chain[0].root, chain[0].start = True, 0.0
        sim = insert_chain(ents, chain, F, cap)
        if sim is None:
            return None
        ents.extend(chain)
    else:
        seq = [e.id for e in sorted((e for e in ents if NPU in e.cpus), key=lambda x: (x.start, x.id))]
        sim = _sim_all(seq, {e.id: e for e in ents}, {e.id: (e.start, e.start + e.dur) for e in ents if NPU not in e.cpus})
    return nodes, ents, jobs, HE, sim, chain


def command_table(out, frames_asr, frames_parse, grounding, cap=None, asr=True, parser=True, n_parse=None, comment=""):
    """frames_asr: xt tables for the ASR window (replicated in order), frames_parse: the table repeated after them.
    Proactive: asr + parser in one table; reactive: asr only (ASR table, n_parse = 0) or parser only (parse table).
    Returns info (planned ends, metrics, power) or None if the chain does not fit in 80 frames."""
    FB = frames_parse["hyper_ms"] if frames_parse else frames_asr[0]["hyper_ms"]
    F = CAPWIN
    if not parser:
        frames = list(frames_asr)
    else:
        frames = list(frames_asr) + [frames_parse] * (n_parse or 80)
    r = _build(frames, asr, parser, grounding, cap, F)
    if r is None:
        return None
    nodes, ents, jobs, HE, sim, chain = r
    if parser and n_parse is None:  # shortest table that holds the chain: rebuild with that many frames
        end = sim[chain[-1].id][1]
        HA = sum(f["hyper_ms"] for f in frames_asr)
        nfr = len(frames_asr) + max(0, int(math.ceil((end - HA - 1e-6) / FB)))
        frames = list(frames_asr) + [frames_parse] * (nfr - len(frames_asr))
        r = _build(frames, asr, parser, grounding, cap, F)
        nodes, ents, jobs, HE, sim, chain = r
    xt.write_table(out, HE, 1, 0, 0.0, list(nodes.values()), len(jobs), ents, comment=comment)
    T = xt.read_table(out)
    info = {"H_ms": round(HE, 3), "frames": len(frames), "frame_ms": FB, "cap_window_ms": F, "cap": cap}
    if asr:
        info["asr_planned_end_ms"] = round(ASR_P50, 2)
    if parser:
        info.update(parser_planned_start_ms=round(sim[chain[0].id][0], 2),
                    parser_planned_end_ms=round(sim[[c for c in chain if c.node == "qh"][-1].id][1], 2),
                    grounding_planned_end_ms=round(sim[chain[-1].id][1], 2))
    simid = {e["id"]: sim[e["id"]] for e in T["ents"] if e["id"] in sim}
    info["metrics"] = metrics(T, F, simid, base_ms=FB)
    info["P_W"], info["P_comp"] = table_power(T)
    return info


def mpc_outage(frame, asr_start=0.0, asr_ms=ASR_P50, nframes=8):
    """split-MPC entries blocked by a synchronous ASR on the A78C team (walker: per-hart lists in start order; an entry
    that would start after its deadline is dropped as stale): (dropped, late, max plan age ms from the last plan before
    the ASR to the first after it)"""
    F = frame["hyper_ms"]
    mp = sorted((e["start"] + f * F, e["dur"], e["rel"] + f * F, e["dl"] + f * F) for f in range(nframes) for e in frame["ents"]
                if frame["nodes"][e["node"]]["model"].endswith("@S"))
    if not mp:
        return None
    t = 0.0
    last = max(s + d for s, d, rel, dl in mp if s < F) - F     # the previous frame's last plan (before the ASR)
    ends, drop, late = [last], 0, 0
    asr_done = False
    for s, d, rel, dl in mp:
        if not asr_done and s >= asr_start - 1e-9 and t <= s:      # the ASR takes the team at its release
            t = max(t, asr_start) + asr_ms
            asr_done = True
        st = max(s, t)
        if st > dl + 1e-9:
            drop += 1
            continue
        en = st + d
        late += en > dl + 1e-9
        ends.append(en)
        t = en
    gaps = [b - a for a, b in zip(ends, ends[1:])]
    nrel = len([1 for s, d, rel, dl in mp if s < F])
    return {"dropped": drop, "late": late, "max_plan_gap_ms": round(max(gaps), 1), "normal_gap_ms": round(F / nrel, 1),
            "asr_ms": asr_ms, "model": "ASR takes the A78C team at its release (before a tied MPC entry); stale MPC entries dropped"}
