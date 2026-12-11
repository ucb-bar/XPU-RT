#!/usr/bin/env python3
"""vq-rt-gantt-hs mode tables of the HIGH-RATE combined workload on the VENTUNO Q (2026-12-02).

Every table is a whole number of 200 ms frames (the hyperperiod of R0 at 15 Hz with the 50 Hz student). One frame:
  NPU   nav chain (depth + segmentation -> ViPlanner) at 20 Hz (R2, R5) or 15 Hz (R0), D = period; student 50 Hz (D 20 ms);
        support net 10 Hz (D 100 ms) in vegetation. Static list schedule of the contention study (hard-smoke gen_hard.py
        sim_xpurt, the board-confirmed XPU-RT arm): non-preemptive fixed priority at op-range group granularity,
        student > nav > support, a lower level's group starts only if it ends before the next higher-level release.
  A55   VAD 40 Hz on CPU 4, elevation map 10 Hz on CPU 5 (time-triggered at their releases).
  S     split MPC v4m3 50 Hz (A78C x4 + GPU) in the gap mode (time-triggered).
Planning cap (Q566 default, xpurt-cap-shed a5b8b050 util_cap.py): every device's modelled utilisation (busy per 200 ms)
must stay at or below 0.91, held strictly. Each phase has a requested configuration and takes the first step of the
xpurt-cap-shed ladder (gen_cap.py order: support rate, then rung R0 -> R2, then navigation rate) that fits the cap, has
no planned deadline miss and ends within the frame. The ASR (SCHED_OTHER, best effort) is outside the RT cap.
Command composites: the parser cost replay (q0 x 4 + qh per call, 6 calls) and the grounding pass (CLIPSeg@352, its 31
op-range groups) are inserted into the NPU list at the earliest position where a list simulation (durations x 1.05) keeps
every deadline that held before the insertion AND (capped arms) every 200 ms window's modelled NPU busy within the cap.
Parser / grounding jobs carry no deadline (never shed); command latency is reported instead.
Tables (index = walker table order; requested -> planned in plan.json):
  0 E   easy (R2 20 Hz)             1 V   vegetation (requested R2 20 Hz + support 10 Hz)
  2 P   people near the trail (requested R0 15 Hz + support 10 Hz)              3 G   gap (R2 20 Hz + MPC 50 Hz)
  4 LP  proactive command: ASR -> parser -> grounding in one table; R2 frames during the ASR, R5 20 Hz after
  5 LA  reactive: R2 frames + ASR      6 LR  reactive: R5 frames + parser + grounding from t = 0
  7 Vn, 8 Pn  no-cap arm: vegetation / people as requested      9 LPn no-cap arm: as LP, chain without the cap
  gen_hs.py -> W/tabs/rt/*.table, plan.json, scenario.json"""
import collections, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import xw_table as xt  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "xpu-rt"))
import util_cap  # noqa: E402
# whisper-npu: vq-rt-gantt-hs's shared paths / profiles (branch vq-rt-gantt-hs, read in place)
HS_TOOLS = os.environ.get("HS_TOOLS", "/scratch2/dima/vq_rt_gantt/hs/XPU-RT/runtime/walker/tools/vq_rt_gantt_hs")
sys.path.insert(0, HS_TOOLS)
from common import W, UNITS, B4, NPU, VAD_CPU, MAP_CPU, SUP_LABEL  # noqa: E402

H = 200.0
CAP, TOL = util_cap.DEFAULT_CAPS["htp"], util_cap.EPS     # Q566: 0.91 per device, held strictly
SLACK = 1.05
CALLS = 6
OUT = os.environ.get("OUTDIR", f"{W}/tabs/" + os.environ.get("RTDIR", "rt"))   # whisper-npu: OUTDIR (outside the hs dir)
os.makedirs(OUT, exist_ok=True)
GR = json.load(open(f"{W}/tabs/groups.json"))
PF = f"{W}/results/prof_hs.json"
if os.path.exists(PF):
    PR = json.load(open(PF))
    PSRC = PR.pop("_src", "in-walker group medians")
else:  # fallback: hard-smoke h02 (g1 walker) + vq-rt-gantt p12
    IW = json.load(open("/scratch2/dima/hard_smoke/board/results/inwalker_prof.json"))["R0_S"]["groups"]
    P12 = json.load(open("/scratch2/dima/vq_rt_gantt/results/prof_groups_p12.json"))
    PR = {"stu": IW["stu"], "da2": IW["da2"], "clip": IW["clip"], "vipl": IW["vipl"], "sup": [10.8],
          "clips": P12["clips"], "da2s": P12["da2s"], "q0": P12["q0"], "qh": P12["qh"]}
    PSRC = "FALLBACK profiles (hard-smoke h02 + vq-rt-gantt p12)"
# ASR planned at 550 ms (ASR_MS): whisper tiny.en under the high-rate NPU load (R2 20 Hz frames) took 507-517 ms, the
# process's first call 535 ms (board runs a04, 21 samples); one cold start took 778 ms (r1_pro, first ASR on the board in
# hours). A late ASR no longer stalls the NPU list with the walker's --defer 1 (the parser call is set aside).
CPU_MS = {"map": 2.089, "vad": 1.555, "mpc": 10.28, "asr": float(os.environ.get("ASR_MS", "550"))}
ASR_P50, ASR_P90 = CPU_MS["asr"], max(CPU_MS["asr"], 549.9)
# whisper-npu: NPU_ASR=PROFILE.json replaces the A78C x4 ASR job by the NPU-encoder ASR: asrn unit 0 (mel, CPU) -> wenc
# (the encoder plan's op-range groups, inserted into the NPU list like the parser chain: earliest position that keeps
# every held deadline and, in capped tables, the 0.91 cap) -> asrn unit 1 (decode, CPU). PROFILE: mel_ms, dec_ms, dec_p90_ms
# (in-walker), wenc_groups [[u0, u1], ...], wenc_ms per group (in-walker medians), cpus (mel / decode team; E / R5 frames have
# no MPC, so the A78C x4).
# whisper-npu (Dima, 2026-12-03): both ASR forms are registered (xpu-rt/asr_forms.py) and the form is chosen per command
# composite from the mode its ASR runs in (asr_forms.choose: NPU when the A78C are contended, CPU when the NPU is tight);
# FORCE_FORM=cpu|npu overrides (comparison tables). The cpu form's walker model is `asrc` (asr form), the npu form's `asr`
# (asrn) + `wenc@H`; both nodes are named asr.
NPU_ASR = os.environ.get("NPU_ASR")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "xpu-rt"))
import asr_forms  # noqa: E402
CPU_P50, CPU_P90 = ASR_P50, ASR_P90
FORM = "cpu"
if NPU_ASR:
    AP = json.load(open(NPU_ASR))
    WG, WMS, ACPUS = AP["wenc_groups"], AP["wenc_ms"], AP["cpus"]
    PSRC += "; NPU-encoder ASR profile " + NPU_ASR


def set_form(f):
    """the ASR form of the next composite: its planned durations and walker model"""
    global FORM, ASR_P50, ASR_P90
    FORM = f
    if f == "npu":
        ASR_P50 = AP["mel_ms"] + SLACK * sum(WMS) + AP["dec_ms"]
        ASR_P90 = AP["mel_ms"] + SLACK * sum(WMS) + AP["dec_p90_ms"]
        MODEL["asr"] = "asr"
    else:
        ASR_P50, ASR_P90 = CPU_P50, CPU_P90
        MODEL["asr"] = "asrc" if NPU_ASR else "asr"
for n in GR:
    assert len(GR[n]) == len(PR[n]), (n, len(GR[n]), len(PR[n]))

RUNG = {"R0": ("da2", "clip"), "R2": ("da2", "clips"), "R5": ("da2s", "clips")}


def ft_parse(ft):
    """frame type RUNG_NAVHZ_SUP[_M]: e.g. R2_20_S5, R0_15_none, R2_20_none_M (+ split MPC 50 Hz)"""
    p = ft.split("_")
    return p[0], int(p[1]), (0 if p[2] == "none" else int(p[2][1:])), len(p) > 3 and p[3] == "M"


def groups(n):
    return [(a, b, t) for (a, b), t in zip(GR[n], PR[n])]


# ---- NPU jobs + the contention study's list schedule (hard-smoke gen_hard.py sim_xpurt, unchanged logic) ------------------
def npu_jobs(frames):
    J = []

    def add(node, inst, rel, dl, preds, prio):
        J.append({"node": node, "inst": inst, "rel": rel, "dl": dl, "preds": preds, "prio": prio, "groups": groups(node)})
        return len(J) - 1
    cnt = collections.Counter()
    for f, ft in enumerate(frames):
        rung, hz, sup, _ = ft_parse(ft)
        dep, seg = RUNG[rung]
        Pn = 1000.0 / hz
        for k in range(int(round(H / Pn))):
            r = f * H + Pn * k
            a = add(dep, cnt[dep], r, r + Pn, [], 2); cnt[dep] += 1
            b = add(seg, cnt[seg], r, r + Pn, [], 2); cnt[seg] += 1
            add("vipl", cnt["vipl"], r, r + Pn, [a, b], 2); cnt["vipl"] += 1
        for j in range(10):
            add("stu", cnt["stu"], f * H + 20.0 * j, f * H + 20.0 * j + 20.0, [], 1); cnt["stu"] += 1
        if sup:
            Ps = 1000.0 / sup
            for k in range(int(round(H / Ps))):
                add("sup", cnt["sup"], f * H + Ps * k, f * H + Ps * k + Ps, [], 3 if sup <= hz else 2); cnt["sup"] += 1
    return J


def sim_xpurt(J, horizon):
    nxt = [0] * len(J); done = [None] * len(J); lastend = [None] * len(J); prev_inst = {}; order = {}
    for i, j in enumerate(J):
        order.setdefault(j["node"], []).append(i)
    for n, L in order.items():
        for a, b in zip(L, L[1:]):
            prev_inst[b] = a
    out, t = [], 0.0
    left = sum(len(j["groups"]) for j in J)
    rels = sorted(set(j["rel"] for j in J))
    while left:
        cand = []
        for i, j in enumerate(J):
            if nxt[i] >= len(j["groups"]) or j["rel"] > t + 1e-9:
                continue
            if any(done[p] is None or done[p] > t + 1e-9 for p in j["preds"]):
                continue
            if nxt[i] == 0 and i in prev_inst and (done[prev_inst[i]] is None or done[prev_inst[i]] > t + 1e-9):
                continue
            if lastend[i] is not None and lastend[i] > t + 1e-9:
                continue
            cand.append((j["prio"], j["rel"], nxt[i] / len(j["groups"]), j["node"] not in ("da2", "da2s"), i))
        cand.sort()
        chosen = None
        for pr, _, _, _, i in cand:
            d = J[i]["groups"][nxt[i]][2]
            if pr <= 1:
                chosen = i
                break
            nh = min([j["rel"] for j in J if j["prio"] < pr and j["rel"] > t + 1e-9] + [horizon + 1e9])
            if t + d <= nh + 1e-9:
                chosen = i
                break
        if chosen is None:
            nr = [r for r in rels if r > t + 1e-9] + [x for x in lastend if x is not None and x > t + 1e-9]
            if not nr:
                raise SystemExit("schedule stuck at %.3f" % t)
            t = min(nr)
            continue
        g = nxt[chosen]
        d = J[chosen]["groups"][g][2]
        out.append((chosen, g, t, d))
        t += d
        lastend[chosen] = t
        nxt[chosen] += 1
        left -= 1
        if nxt[chosen] == len(J[chosen]["groups"]):
            done[chosen] = t
    return out


MODEL = {"stu": "stu@H", "da2": "da2@H", "da2s": "da2s@H", "clip": "clip@H", "clips": "clips@H", "vipl": "vipl@H",
         "sup": "sup@H", "q": "q0@H", "qh": "qh@H", "gnd": "clip@H", "map": "map", "vad": "vad", "mpc": "v4m3@S", "asr": "asr", "wenc": "wenc@H"}


class Tab:
    """entries of one table: jobs -> xt.Entry with intra-job group chains, DAG preds and instance order"""

    def __init__(self, HE):
        self.HE, self.ents, self.jobs, self.last, self.inst_last = HE, [], 0, {}, collections.defaultdict(list)
        self.nodes = {}

    def add_job(self, node, inst, rel, dl, grps, starts, cpus, preds=(), root_gate=True, period=None):
        """grps [(u0, u1, ms)], starts per group (planned); preds: job keys whose last entry precedes the first group"""
        self.nodes.setdefault(node, (node, MODEL[node], period if period is not None else self.HE,
                                     (dl - rel) if period is not None else self.HE))
        job, ids = self.jobs, []
        self.jobs += 1
        tot = sum(g[2] for g in grps)
        for gi, ((u0, u1, ms), st) in enumerate(zip(grps, starts)):
            eid = len(self.ents)
            rem = tot - sum(g[2] for g in grps[:gi])
            if gi:
                pr = [(ids[-1], 0)]
            else:
                pr = [(self.last[p], 0) for p in preds]
                prev = self.inst_last[node]
                pr += [(prev[-1], 0)] if prev else []
            self.ents.append(xt.Entry(id=eid, node=node, inst=inst, group=gi, job=job, u0=u0, u1=u1, start=st, dur=ms, rem=rem,
                                      rel=rel, dl=dl, root=(gi == 0 and root_gate), cpus=list(cpus), preds=pr))
            ids.append(eid)
        self.last[(node, inst)] = ids[-1]
        self.inst_last[node].append(ids[-1])
        return ids

    def close(self):
        """first instance of each node waits for the previous epoch's last instance (eoff 1)"""
        first = {}
        for e in self.ents:
            if e.group == 0 and e.node not in first:
                first[e.node] = e
        for n, e in first.items():
            if self.inst_last[n]:                   # chain nodes (parser, grounding) run once per table: no carry
                e.preds.append((self.inst_last[n][-1], 1))

    def write(self, path, comment, epochs=1):
        self.close()
        xt.write_table(path, self.HE, epochs, 0, 0.0, list(self.nodes.values()), self.jobs, self.ents, comment=comment)


def build(frames, asr=False):
    """base frames: NPU list schedule + CPU lanes; returns Tab, NPU job list, schedule"""
    HE = len(frames) * H
    J = npu_jobs(frames)
    S = sim_xpurt(J, HE)
    T = Tab(HE)
    by = collections.defaultdict(list)
    for i, g, s, d in S:
        by[i].append(s)
    jk = {}
    for i, j in sorted(enumerate(J), key=lambda x: by[x[0]][0]):
        per = j["dl"] - j["rel"]
        T.add_job(j["node"], j["inst"], j["rel"], j["dl"], j["groups"], by[i], NPU,
                  preds=[(J[p]["node"], J[p]["inst"]) for p in j["preds"]], period=per)
        jk[i] = (j["node"], j["inst"])
    cnt = collections.Counter()
    for f, ft in enumerate(frames):
        for k in range(8):
            r = f * H + 25.0 * k
            T.add_job("vad", cnt["vad"], r, r + 25.0, [(0, 1, CPU_MS["vad"])], [r], VAD_CPU, period=25.0); cnt["vad"] += 1
        for k in range(2):
            r = f * H + 100.0 * k
            T.add_job("map", cnt["map"], r, r + 100.0, [(0, 1, CPU_MS["map"])], [r], MAP_CPU, period=100.0); cnt["map"] += 1
        if ft_parse(ft)[3]:
            for k in range(10):
                r = f * H + 20.0 * k
                T.add_job("mpc", cnt["mpc"], r, r + 20.0, [(0, 1, CPU_MS["mpc"])], [r], B4, period=20.0); cnt["mpc"] += 1
    if asr and FORM == "npu":        # whisper-npu: unit 0 (mel) here; wenc + decode in npu_asr (needs the NPU list)
        T.add_job("asr", 0, 0.0, HE, [(0, 1, AP["mel_ms"])], [0.0], ACPUS)
    elif asr:
        T.add_job("asr", 0, 0.0, HE, [(0, 1, ASR_P50)], [0.0], B4)
    return T, J, S


def npu_asr(T, cap):
    """whisper-npu: the wenc groups after the mel (NPU list insertion as insert_chain), then the decode on ACPUS after both"""
    mel = T.ents[T.last[("asr", 0)]]
    big = T.HE + 1e4
    chain, prev = [], mel.id
    for gi, ((u0, u1), ms) in enumerate(zip(WG, WMS)):
        eid = len(T.ents) + len(chain)
        chain.append(xt.Entry(id=eid, node="wenc", inst=0, group=gi, job=T.jobs, u0=u0, u1=u1, start=0.0, dur=ms,
                              rem=sum(WMS[gi:]), rel=0.0, dl=big, root=False, cpus=list(NPU), preds=[(prev, 0)]))
        prev = eid
    T.nodes.setdefault("wenc", ("wenc", MODEL["wenc"], T.HE, big))
    T.jobs += 1
    if not insert_chain(T, chain, cap):
        return False
    mel.rem = AP["mel_ms"] + sum(WMS) + AP["dec_ms"]
    st = max(mel.start + mel.dur, chain[-1].start + chain[-1].dur)
    dec = xt.Entry(id=len(T.ents), node="asr", inst=0, group=1, job=mel.job, u0=1, u1=2, start=st, dur=AP["dec_ms"],
                   rem=AP["dec_ms"], rel=mel.rel, dl=mel.dl, root=False, cpus=list(ACPUS), preds=[(mel.id, 0), (chain[-1].id, 0)])
    T.ents.append(dec)
    T.last[("asr", 0)] = dec.id
    T.inst_last["asr"] = [dec.id]
    return dec.start + dec.dur <= T.HE + 1e-6         # the decode ends inside the table (else: one more frame)


def util(T):
    """modelled utilisation per device and per 200 ms frame (ASR excluded: best effort)"""
    nf = int(round(T.HE / H))
    U = collections.defaultdict(lambda: [0.0] * nf)
    for e in T.ents:
        if e.node == "asr":
            continue
        f = min(nf - 1, int(e.start // H))
        devs = ["NPU"] if 16 in e.cpus else (["S (A78C x4 + GPU)"] if e.node == "mpc" else [f"A55 {e.cpus[0]}"])
        for d in devs:
            U[d][f] += e.dur / H
    return {d: [round(x, 4) for x in v] for d, v in U.items()}


def planned_misses(T):
    """jobs whose planned end (list sim, durations as profiled) is after their deadline"""
    sim = npu_sim(T, [e.id for e in sorted((e for e in T.ents if 16 in e.cpus), key=lambda x: (x.start, x.id))], 1.0)
    last = {}
    for e in T.ents:
        last[(e.node, e.inst)] = e
    m = collections.Counter()
    for (n, i), e in last.items():
        if e.id in sim and sim[e.id][1] > e.dl + 1e-6:
            m[n] += 1
    return dict(m)


def npu_sim(T, seq, slack):
    byid = {e.id: e for e in T.ents}
    other = {e.id: (e.start, e.start + e.dur) for e in T.ents if 16 not in e.cpus}
    t, out = 0.0, {}
    for i in seq:
        e = byid[i]
        s = t
        if e.root:
            s = max(s, e.start)
        for p, o in e.preds:
            if o == 0:
                pe = out.get(p, other.get(p))
                if pe is not None:
                    s = max(s, pe[1])
        out[i] = (s, s + e.dur * slack)
        t = s + e.dur * slack
    return out


def insert_chain(T, chain, cap):
    """insert chain entries (NPU, in order) into T's NPU list; see the module doc"""
    byid = {e.id: e for e in T.ents}
    seq = [e.id for e in sorted((e for e in T.ents if 16 in e.cpus), key=lambda x: (x.start, x.id))]
    lastg = {}
    for e in T.ents:
        lastg[(e.node, e.inst)] = e.id
    dl_ids = {i for i in lastg.values() if 16 in byid[i].cpus}
    sim0 = npu_sim(T, seq, SLACK)
    held = {i for i in dl_ids if sim0[i][1] <= byid[i].dl + 1e-6}
    nf = int(round(T.HE / H))

    def ok(sim):
        if any(sim[i][1] > byid[i].dl + 1e-6 for i in held):
            return False
        if cap is not None:
            b = [0.0] * (nf + 50)
            for i, (s, en) in sim.items():
                b[int(s // H)] += byid[i].dur
            if max(b) > (cap + TOL) * H + 1e-6:
                return False
        return sim[seq_last[0]][1] <= T.HE + 1e-6
    seq_last = [None]
    for c in chain:
        T.ents.append(c); byid[c.id] = c
        base = npu_sim(T, seq, SLACK)
        pe = 0.0
        for p, o in c.preds:
            if p in base:
                pe = max(pe, base[p][1])
            elif 16 not in byid[p].cpus:
                pe = max(pe, byid[p].start + byid[p].dur)
        k0 = 0
        while k0 < len(seq) and base[seq[k0]][1] <= pe - 25.0:
            k0 += 1
        for p, o in c.preds:
            if p in seq:
                k0 = max(k0, seq.index(p) + 1)
        seq_last[0] = c.id
        best = None
        for k in range(k0, len(seq) + 1):
            if k < len(seq):
                nx = byid[seq[k]]
                if nx.group > 0 and MODEL[nx.node] == MODEL[c.node]:
                    continue                    # never inside a run of groups of the same model (one arena)
            trial = seq[:k] + [c.id] + seq[k:]
            sim = npu_sim(T, trial, SLACK)
            if ok(sim):
                best = trial
                break
        if best is None:
            return False
        seq = best
    sim1 = npu_sim(T, seq, 1.0)                 # planned (as profiled) times: keep the list order in the table
    for i, (s, en) in sim1.items():
        byid[i].start = s
    return True


def chain_entries(T, after_asr, calls=CALLS):
    """parser calls (q0 x4 + qh) then the grounding pass (CLIPSeg@352, op-range groups), each pred on the previous"""
    out = []
    prev = T.last[("asr", 0)] if after_asr else None
    big = T.HE + 1e4                            # no deadline: never shed (latency is reported)

    def mk(node, inst, gi, job, u0, u1, ms, rem, root):
        nonlocal prev
        eid = len(T.ents) + len(out)
        e = xt.Entry(id=eid, node=node, inst=inst, group=gi, job=job, u0=u0, u1=u1, start=0.0, dur=ms, rem=rem, rel=0.0,
                     dl=big, root=root, cpus=list(NPU), preds=[(prev, 0)] if prev is not None else [])
        out.append(e); prev = eid
        return e
    for c in range(calls):
        for k in range(5):
            nd, md = ("q", "q0") if k < 4 else ("qh", "qh")
            ms = PR[md][0]
            mk(nd, c * 4 + k if nd == "q" else c, 0, T.jobs, 0, UNITS[md], ms, ms, root=(prev is None))
            T.nodes.setdefault(nd, (nd, MODEL[nd], T.HE, big))
            T.jobs += 1
    G = groups("clip")
    tot = sum(g[2] for g in G)
    for gi, (u0, u1, ms) in enumerate(G):
        mk("gnd", 0, gi, T.jobs, u0, u1, ms, tot - sum(g[2] for g in G[:gi]), root=False)
    T.nodes.setdefault("gnd", ("gnd", MODEL["gnd"], T.HE, big))
    T.jobs += 1
    return out


def lang(frames_fn, n0, asr, chain, cap, name, comment):
    """grow the table frame by frame until the chain fits"""
    for n in range(n0, n0 + 30):
        frames = frames_fn(n)
        T, J, S = build(frames, asr=asr)
        if asr and FORM == "npu" and not npu_asr(T, cap):
            continue
        if not chain:
            T.write(f"{OUT}/{name}.table", comment)
            info = {"frames": frames, "H_ms": T.HE, "util_per_frame": util(T)}
            if asr:
                d = T.ents[T.last[("asr", 0)]]
                info["asr_planned_end_ms"] = round(d.start + d.dur, 2)
                info["asr_form"] = FORM
            return T, info
        ch = chain_entries(T, after_asr=asr)
        if insert_chain(T, ch, cap):
            byid = {e.id: e for e in T.ents}
            info = {"frames": frames, "H_ms": T.HE, "parser_planned_start_ms": round(ch[0].start, 2),
                    "parser_planned_end_ms": round(max(e.start + e.dur for e in ch if e.node in ("q", "qh")), 2),
                    "grounding_planned_end_ms": round(ch[-1].start + ch[-1].dur, 2)}
            if asr:
                info["asr_planned_end_ms"] = ASR_P50
                info["asr_form"] = FORM
                if FORM == "npu":
                    d = T.ents[T.last[("asr", 0)]]
                    w = [e for e in T.ents if e.node == "wenc"]
                    info.update(asr_planned_end_ms=round(d.start + d.dur, 2), wenc_planned_start_ms=round(w[0].start, 2),
                                wenc_planned_end_ms=round(w[-1].start + w[-1].dur, 2))
            T.write(f"{OUT}/{name}.table", comment)
            info["util_per_frame"] = util(T)
            return T, info
    raise SystemExit(f"{name}: chain does not fit in {n0 + 30} frames")


def within_cap(U):
    return all(max(v) <= CAP + TOL for v in U.values())


RATES, RUNGS, SUPR = (20, 15, 10), ("R0", "R2"), (10, 5, 0)


def ladder(req):
    """xpurt-cap-shed gen_cap.py order: support rate first (10 -> 5 -> off), then the navigation rung (R0 -> R2, support
    back at its requested rate), then the navigation rate (20 -> 15 -> 10 Hz); MPC and student never degraded"""
    r0, f0, s0, m = ft_parse(req)
    out = []
    for f in [x for x in RATES if x <= f0]:
        for r in RUNGS[RUNGS.index(r0):]:
            for sr in [x for x in SUPR if x <= s0] if s0 else [0]:
                c = f"{r}_{f}_{'S' + str(sr) if sr else 'none'}" + ("_M" if m else "")
                if c not in out:
                    out.append(c)
    return out


plan = {"cap": CAP, "cap_rule": "util_cap.py (xpurt-cap-shed a5b8b050): every device's modelled busy per 200 ms <= 0.91",
        "profiles": PSRC, "support_net": SUP_LABEL, "modes": {}, "ladders": {}}
REQ = {"E": "R2_20_none", "V": "R2_20_S10", "P": "R0_15_S10", "G": "R2_20_none_M"}
names = {"E": "easy", "V": "vegetation", "P": "people near the trail", "G": "gap"}
chosen = {}
for ph, req in REQ.items():
    plan["ladders"][ph] = []
    for o in ladder(req):
        T, J, S = build([o])
        U = util(T); pm = planned_misses(T)
        mk = max(e.start + e.dur for e in T.ents if 16 in e.cpus)
        okk = within_cap(U) and not pm and mk <= H + 1e-6
        plan["ladders"][ph].append({"option": o, "U": {d: v[0] for d, v in U.items()}, "planned_misses": pm,
                                    "planned_end_ms": round(mk, 2), "accepted": okk})
        print(f"[{ph}] {o}: U {dict((d, v[0]) for d, v in U.items())} end {mk:.1f} planned misses {pm} -> {'OK' if okk else 'rejected'}")
        if okk:
            chosen[ph] = o
            break
    assert ph in chosen, ph
for ph in ("E", "V", "P", "G"):
    T, J, S = build([chosen[ph]])
    T.write(f"{OUT}/{ph}.table", f"vq-rt-gantt-hs {ph} ({names[ph]}: requested {REQ[ph]}, planned {chosen[ph]} under the 0.91 cap): "
            "contention-study list schedule")
    plan["modes"][ph] = {"requested": REQ[ph], "planned": chosen[ph], "U": util(T), "planned_misses": planned_misses(T),
                         "entries": len(T.ents)}


def a78c_contended(frames):
    """the cpu form's A78C x4 team overlaps protected (deadline) work on an A78C inside its window"""
    set_form("cpu")
    T, J, S = build(frames, asr=True)
    return any(e.node != "asr" and set(e.cpus) & set(B4) and e.start < CPU_P50 and e.start + e.dur > 0.0 for e in T.ents)


def form_for(ft, cap=CAP):
    """asr_forms.choose for a command whose ASR runs on frames of type ft"""
    if not NPU_ASR:
        return "cpu", {"reason": "NPU_ASR not given: cpu form only"}
    nf = math.ceil(CPU_P90 / H)
    con = a78c_contended([ft] * nf)
    set_form("npu")
    T, J, S = build([ft] * 2, asr=True)
    feas = npu_asr(T, cap)
    if not feas:                                 # peak of the encoder inserted with deadline checks only
        T, J, S = build([ft] * 2, asr=True)
        npu_asr(T, None)
    peak = max(util(T).get("NPU", [0.0]))
    f, why = asr_forms.choose(con, feas, peak, cap if cap is not None else CAP)
    f = os.environ.get("FORCE_FORM", f)
    return f, {"frames": ft, "a78c_contended": con, "npu_feasible": feas, "npu_peak_with_encoder": round(peak, 4),
               "chosen": f, "reason": why + (" [FORCE_FORM]" if os.environ.get("FORCE_FORM") else "")}


plan["asr_forms"] = {"registry": asr_forms.FORMS, "sources": asr_forms.SOURCES, "headroom_min": asr_forms.NPU_HEADROOM_MIN,
                     "choices": {}}
# command composites (capped): R2 20 Hz frames while the ASR runs, then the light rung R5 at 20 Hz for the parse
E, L5 = chosen["E"], "R5_20_none"
f, why = form_for(E)
plan["asr_forms"]["choices"]["E (LP, LA, LPn)"] = why
set_form(f)
fa = int(ASR_P50 // H)                          # frames fully inside the planned ASR keep R2, then R5
_, plan["LP"] = lang(lambda n: [E] * fa + [L5] * (n - fa), fa + 3, True, True, CAP, "LP",
                     "vq-rt-gantt-hs LP (proactive command): ASR -> parser -> grounding, R2 frames during the ASR, R5 20 Hz after; capped")
FA = math.ceil(ASR_P90 / H)
_, plan["LA"] = lang(lambda n: [E] * n, FA, True, False, CAP, "LA", "vq-rt-gantt-hs LA (reactive): R2 frames + the ASR")
_, plan["LR"] = lang(lambda n: [L5] * n, 3, False, True, CAP, "LR",
                     "vq-rt-gantt-hs LR (reactive): R5 20 Hz frames + parser + grounding from t = 0; capped")
# no-cap arm: the requested configurations as asked, chain inserted with deadline checks only
for ph, tn in (("V", "Vn"), ("P", "Pn")):
    T, J, S = build([REQ[ph]])
    T.write(f"{OUT}/{tn}.table", f"vq-rt-gantt-hs {tn} (no-cap arm, {names[ph]}): requested {REQ[ph]} planned as asked")
    plan["modes"][tn] = {"requested": REQ[ph], "planned": REQ[ph], "U": util(T), "planned_misses": planned_misses(T),
                         "entries": len(T.ents)}
_, plan["LPn"] = lang(lambda n: [E] * fa + [L5] * (n - fa), fa + 3, True, True, None, "LPn",
                      "vq-rt-gantt-hs LPn (no-cap arm): as LP (R2 during the ASR, R5 after) but the chain is inserted with deadline checks only")
# whisper-npu: a voice command in the vegetation phase (V frames near the NPU cap): the reactive ASR table of that mode
# with the form the planner chooses (LV) and with the other form (LVx, for the board comparison); not in the scenario
V = chosen["V"]
fv, why = form_for(V)
plan["asr_forms"]["choices"]["V (LV)"] = why
for tn, ff in (("LV", fv), ("LVx", "npu" if fv == "cpu" else "cpu")):
    set_form(ff)
    _, plan[tn] = lang(lambda n: [V] * n, math.ceil(ASR_P90 / H), True, False, CAP, tn,
                       f"whisper-npu {tn}: vegetation frames ({V}) + the ASR, {ff} form ({'planner choice' if tn == 'LV' else 'the other form, comparison'})")
    plan[tn]["asr_form"] = ff
set_form(f)
TABLES = ["E", "V", "P", "G", "LP", "LA", "LR", "Vn", "Pn", "LPn"]
plan["tables"] = TABLES
# scenario: world timeline (s) and the arms' mode sequences (epoch counts per table; 200 ms base epochs)
world = {"veg": [2.1, 4.5], "people": [5.3, 7.7], "gap": [8.5, 10.9], "voice_onset": 11.4, "speech_end": 12.7, "eou_detect": 13.0,
         "end": 17.0}


def seq(parts):
    s, t, n = [], 0.0, 0
    for tab, k in parts:
        s.append(f"{TABLES.index(tab)}:{k}")
        t += (plan[tab]["H_ms"] / 1e3 if tab in ("LP", "LA", "LR", "LPn") else 0.2) * k
        n += k
    return ",".join(s), n, round(t, 3)


def tail(t_used):
    return int(round((world["end"] - t_used) / 0.2))


pro = [("E", 8), ("V", 15), ("E", 1), ("P", 15), ("E", 1), ("G", 15), ("E", 10), ("LP", 1)]
rea = [("E", 11), ("V", 12), ("E", 4), ("P", 12), ("E", 4), ("G", 12), ("E", 10), ("LA", 1), ("LR", 1)]
noc = [("E", 8), ("Vn", 15), ("E", 1), ("Pn", 15), ("E", 1), ("G", 15), ("E", 10), ("LPn", 1)]
SC = {"_comment": "vq-rt-gantt-hs scenario: 200 ms base epochs. World (s): easy 0-2.1, vegetation 2.1-4.5, easy 4.5-5.3, people "
      "near the trail 5.3-7.7, easy 7.7-8.5, gap 8.5-10.9, easy 10.9-, voice onset 11.4, speech end 12.7, VAD end-of-utterance "
      "detection 13.0 (+0.3 s hangover), easy after the command. Proactive: switch at the boundary 0.5 s before arrival, "
      "on exit at the first boundary after it, command chain as one table from the EOU detection, prewarm 3 ms, latch 6 ms. "
      "Reactive: switch at the first boundary after arrival / exit + one nav frame (50 ms at 20 Hz, 66.7 ms at 15 Hz), ASR "
      "table at the EOU, parse table at the first boundary after the ASR p90, no prewarm, latch 2 ms. Both run the Q566 "
      "defaults: tables planned under the 0.91 cap along the xpurt-cap-shed ladder, walker shedding on (vq default). No-cap: "
      "proactive switching, the requested configurations planned as asked, chain without the cap, --shed 0.",
      "tables": TABLES, "world": world, "cap": CAP}
for arm, parts, lat, pw, shed in (("pro", pro, 6000, 3000, 1), ("rea", rea, 2000, 0, 1), ("noc", noc, 6000, 3000, 0)):
    s, n, t = seq(parts)
    k = tail(t)
    s += f",0:{k}"
    SC[arm] = {"seq": s, "epochs": n + k, "latch_us": lat, "prewarm_us": pw, "shed": shed}
json.dump(SC, open(f"{OUT}/scenario.json", "w"), indent=1)
if NPU_ASR:                              # whisper-npu: hs.models with the NPU-encoder ASR (asrn + wenc) for the asr line
    import importlib.util  # noqa: E402  (this dir's common.py; `common` is vq-rt-gantt-hs's)
    _sp = importlib.util.spec_from_file_location("wn_common", os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py"))
    WN = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(WN)
    ML = []
    for ln in open(f"{W}/tabs/hs.models").read().splitlines():
        if ln.startswith("model asr asr "):       # both forms: asrc (cpu form, the original line), asr + wenc (npu form)
            ML += [ln.replace("model asr asr ", "model asrc asr ")] + WN.speech_lines()
        elif ln.startswith("event "):
            ML.append(ln + " asr asrc wenc")
        elif ln == "shed asr 3":
            ML += [ln, "shed asrc 3", "shed wenc 3"]
        else:
            ML.append(ln)
    open(f"{OUT}/hs_npu.models", "w").write("\n".join(ML) + "\n")
    plan["npu_asr"] = {"profile": AP, "models": f"{OUT}/hs_npu.models"}
json.dump(plan, open(f"{OUT}/plan.json", "w"), indent=1)
print(json.dumps({k: v for k, v in plan.items() if k in ("LP", "LA", "LR", "LPn")}, indent=1)[:3000])
print(json.dumps({a: SC[a] for a in ("pro", "rea", "noc")}, indent=1))
