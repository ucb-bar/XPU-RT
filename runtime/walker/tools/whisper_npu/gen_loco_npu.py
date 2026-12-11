#!/usr/bin/env python3
"""whisper-npu: loco-compound's arm a proactive command table (X+C: full fidelity, cap off, split MPC v4m3@S at 50 Hz on the
A78C x4 + GPU beside the command) with the NPU-encoder ASR instead of the A78C x4 ASR team job that blocked the split MPC
(C786 a: the walker failed the command explicitly).
Command chain: asrn unit 0 (mel, MEL_CPUS) -> wenc op-range groups (NPU list insertion as compound.insert_chain: deadlines
only, arm a has no cap) -> asrn unit 1 (decode, DEC_CPUS) -> the 6 parser calls + grounding (compound._chain, unchanged).
While the command's CPU part runs (t = 0 .. planned decode end + MARGIN_MS), every split-MPC entry runs on the A78C x3 team
(0-2; the gmpc split is byte-identical for any team width, gate w02) with its duration scaled by the measured x3 / x4 plan
time, so A78C 3 is free for the mel and the decode. The rest of the table is loco-compound's (compound.py, read in place).
  gen_loco_npu.py PROFILE.json OUT_DIR   (PROFILE: mel_ms, dec_ms, wenc_groups, wenc_ms, mel_cpus, dec_cpus, mpc_b3_over_b4,
                                          margin_ms) -> OUT_DIR/C.table, loco_npu.models, info.json"""
import json, os, sys
LOCO = os.environ.get("LOCO_TOOLS", "/scratch2/dima/loco_compound/board/XPU-RT/runtime/walker/tools/loco_compound")
sys.path.insert(0, LOCO)
import compound as K  # noqa: E402
import xw_table as xt  # noqa: E402
import importlib.util  # noqa: E402
_sp = importlib.util.spec_from_file_location("wn_common", os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py"))
WN = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(WN)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "xpu-rt"))
import asr_forms  # noqa: E402
AP = json.load(open(sys.argv[1]))
ORIG_BUILD = K._build
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
B4 = [0, 1, 2, 3]
B3 = [0, 1, 2]
INFO = {}


def _build_npu(frames, asr, parser, grounding, cap, F):
    nodes, ents, jobs, HE = K.PC.composite(frames)
    nid, first = len(ents), None
    if asr:
        WMS = AP["wenc_ms"]
        mel = xt.Entry(id=nid, node="asr", inst=0, group=0, job=len(jobs), u0=0, u1=1, start=0.0, dur=AP["mel_ms"],
                       rem=AP["mel_ms"] + sum(WMS) + AP["dec_ms"], rel=0.0, dl=HE, root=True, cpus=list(AP["mel_cpus"]), preds=[])
        jobs[("asr", 0)] = len(jobs); nodes["asr"] = ("asr", "asr", HE, HE)
        ents.append(mel); nid += 1
        jobs[("wenc", 0)] = len(jobs); nodes["wenc"] = ("wenc", "wenc@H", HE, HE)
        wch, prev = [], mel.id
        for gi, ((u0, u1), ms) in enumerate(zip(AP["wenc_groups"], WMS)):
            wch.append(xt.Entry(id=nid, node="wenc", inst=0, group=gi, job=jobs[("wenc", 0)], u0=u0, u1=u1, start=0.0, dur=ms,
                                rem=sum(WMS[gi:]), rel=0.0, dl=HE, root=False, cpus=[K.NPU], preds=[(prev, 0)]))
            prev = nid; nid += 1
        sim = K.insert_chain(ents, wch, F, cap)
        if sim is None:
            return None
        ents.extend(wch)
        # the form choice (asr_forms.choose): the cpu form's A78C x4 team vs protected split-MPC entries in its window;
        # the npu form's NPU peak per cap window (100 ms) with the encoder inserted, against the planner's cap 0.91
        con = any(e.node == "mpc" and set(e.cpus) & set(B4) and e.start < K.ASR_P50 for e in ents)
        byid = {e.id: e for e in ents}
        wb = K._wbusy({i: v for i, v in sim.items() if i in byid}, byid, F)
        peak = max(wb.values()) / F if wb else 0.0
        f, why = asr_forms.choose(con, True, peak, 0.91)
        f = os.environ.get("FORCE_FORM", f)
        INFO["asr_form_choice"] = {"a78c_contended": con, "npu_feasible": True, "npu_peak_with_encoder": round(peak, 4),
                                   "chosen": f, "reason": why}
        if f == "cpu":                          # loco-compound's own composite, the asr node on the cpu form's model
            r = ORIG_BUILD(frames, asr, parser, grounding, cap, F)
            if r is not None:
                r[0]["asr"] = ("asr", "asrc", r[3], r[3])
            return r
        st = max(mel.start + mel.dur, sim[wch[-1].id][1])
        dec = xt.Entry(id=nid, node="asr", inst=0, group=1, job=jobs[("asr", 0)], u0=1, u1=2, start=st, dur=AP["dec_ms"],
                       rem=AP["dec_ms"], rel=0.0, dl=HE, root=False, cpus=list(AP["dec_cpus"]), preds=[(mel.id, 0), (wch[-1].id, 0)])
        ents.append(dec); nid += 1
        first = dec.id
        tend = dec.start + dec.dur + AP["margin_ms"]
        nb3 = 0
        for e in ents:                       # split MPC on the A78C x3 while A78C 3 serves the command
            if e.node == "mpc" and sorted(e.cpus) == B4 and e.start < tend:
                e.cpus = list(B3); e.dur *= AP["mpc_b3_over_b4"]; e.rem *= AP["mpc_b3_over_b4"]; nb3 += 1
        INFO.update(mel_end_ms=round(mel.start + mel.dur, 2), wenc_start_ms=round(sim[wch[0].id][0], 2),
                    wenc_end_ms=round(sim[wch[-1].id][1], 2), asr_planned_end_ms=round(dec.start + dec.dur, 2),
                    mpc_b3_window_ms=round(tend, 2), mpc_b3_entries=nb3)
    sim, chain = None, []
    if parser:
        chain = K._chain(nid, jobs, nodes, HE, first, grounding)
        sim = K.insert_chain(ents, chain, F, cap)
        if sim is None:
            return None
        ents.extend(chain)
    else:
        seq = [e.id for e in sorted((e for e in ents if K.NPU in e.cpus), key=lambda x: (x.start, x.id))]
        sim = K._sim_all(seq, {e.id: e for e in ents}, {e.id: (e.start, e.start + e.dur) for e in ents if K.NPU not in e.cpus})
    return nodes, ents, jobs, HE, sim, chain


K._build = _build_npu
K.CHAIN_NODES = tuple(K.CHAIN_NODES) + ("wenc",)       # the encoder is command work; its energy is not in the power fit (0 here)
K.COMP["wenc"], K.EN["wenc"] = "command", 0.0
K.COMP["asrc"], K.EN["asrc"] = "command", K.EN["asr"]     # the cpu form under its walker model name
X = xt.read_table(f"{K.W}/solve/X_w/cpsat.table")
i = K.command_table(f"{OUT}/C.table", [X] * 6, X, "clip", cap=None,
                    comment="whisper-npu: loco-compound arm a command (proactive, one table): X_w frames, NPU-encoder ASR "
                            "(mel / decode on A78C 3, split MPC on A78C x3 meanwhile), chain immediate, cap None")
i.update(INFO)
i["goal_ms"] = i["grounding_planned_end_ms"]
json.dump({"profile": AP, "info": i}, open(f"{OUT}/info.json", "w"), indent=1, default=str)
ML = []
for ln in open("/scratch2/dima/loco_compound/board/stage/tabs/loco.models").read().splitlines():
    ML += ([ln.replace("model asr asr ", "model asrc asr ")] + WN.speech_lines()) if ln.startswith("model asr asr ") else [ln]
ML += ["event q qh gnd asr asrc wenc"]
open(f"{OUT}/loco_npu.models", "w").write("\n".join(ML) + "\n")
print(json.dumps({k: v for k, v in i.items() if k not in ("metrics",)}, default=str)[:1500])
