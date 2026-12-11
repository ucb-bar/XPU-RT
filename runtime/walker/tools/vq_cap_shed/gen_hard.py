#!/usr/bin/env python3
"""hard-smoke Smoke 1 (2026-12-02, PRELIMINARY): NPU contention on the VENTUNO Q when the task gets harder.
(The study's generator, hard_smoke/board/code/gen_hard.py in the study folder, kept here for vq_cap_shed/gen_cap.py; only the
xw_table import path differs. Its profiles are read from the study folder.)

Workload per config (one NPU, hyperperiod 200 ms):
  nav chain (DA-V2 252x448 + CLIPSeg -> ViPlanner) at 10 / 15 / 20 Hz, rung R0 (CLIPSeg 352) or R2 (CLIPSeg 160), D = period
  support net (DINOv2-S sups2_224x308 or DINOv2-B supb_224x308) at 0 / 5 / 10 Hz, D = period
  perceptive DiffuseLoco student (dg5 ft3, 2-pass, hoisted) at 50 Hz, D 20 ms
Profiles: in-walker op-range group profiles of vq-concurrent (tabs/prof_all.json, groups.json) for DA-V2 / CLIPSeg /
ViPlanner; ft3 student 0.73 ms in-walker exec (C759); support nets from `htp run --prof` + `htp cutmap` of this study
(out/h01, the g1 walker's htp + skel a66c3aaf), cut into ~1 ms safe op-range groups as proto5 / vq-concurrent.

Arms (same as vq-concurrent):
  xpurt: one NPU lane, static time-triggered list schedule from a non-preemptive fixed-priority simulation at op-range
         group granularity: student > nav chain > support (rate-monotonic, nav before support on ties); a group of a
         lower level starts only if it ends before the next release of a higher level (gap fitting).
  base : one NPU lane per network, whole jobs released with the frame, NPU mutex in arrival order.

  gen_hard.py model    host screen (MODELLED): utilisation, steady-state response p50 / p99 / misses and path age for
                       both arms over 10 hyperperiods (first 2 dropped) -> results/model.json, results/model_table.md
  gen_hard.py tabs CFG ...   board tables + models files for the chosen configs -> tabs/
CFG = <rung>_<navHz>_<sup> e.g. R0_15_S10, R2_20_B5, R0_10_none.
"""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import json
import statistics as st
import sys

W = f"{STUDY_ROOT}/hard_smoke/board"
C = f"{STUDY_ROOT}/vq_concurrent"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # this tree's xw_table (same as vq-concurrent's)
import xw_table as xt  # noqa: E402

H = 200.0
STU_MS = 0.73
LV = "/home/arduino/xpurt_loco_vision"


def profop(path):
    R = []
    for ln in open(path):
        w = ln.split()
        if w and w[0] == "PROFOP":
            R.append(float(w[5]))
    return R


def cutmap(path):
    C_ = {}
    for ln in open(path):
        w = ln.split()
        if w and w[0] == "CUT":
            C_[int(w[1])] = int(w[3])
    return C_


def sup_groups(name, target=1.0):
    ms = profop(f"{W}/out/h01/prof_{name}.txt")
    cm = cutmap(f"{W}/out/h01/cut_{name}.txt")
    allowed = [i for i in range(1, len(ms)) if cm.get(i, 1) == 0]
    pre = [0.0]
    for x in ms:
        pre.append(pre[-1] + x)
    T = pre[-1]
    G = max(1, round(T / target))
    cuts, last = [], 0
    for k in range(1, G):
        cand = [i for i in allowed if i > last]
        if not cand:
            break
        b = min(cand, key=lambda i: abs(pre[i] - T * k / G))
        if b in cuts:
            continue
        cuts.append(b)
        last = b
    b = [0] + cuts + [len(ms)]
    groups = [[0 if g == 0 else 1 + b[g], 1 + b[g + 1]] for g in range(len(b) - 1)]
    est = [round(pre[b[g + 1]] - pre[b[g]], 4) for g in range(len(b) - 1)]
    return groups, est


def load_profiles():
    GR = json.load(open(f"{C}/tabs/groups.json"))
    P = json.load(open(f"{C}/tabs/prof_all.json"))
    ng = {}
    for k in ("clip352", "clip160", "da2_252", "vipl"):
        ng[k] = (GR[k]["groups"], P[k])
    ng["stu"] = ([[0, 373]], [STU_MS])
    ng["supS"] = sup_groups("sups2_224x308")
    ng["supB"] = sup_groups("supb_224x308")
    if os.environ.get("PROF", "inwalker") == "inwalker":
        # in-walker group exec medians of the g1 walker gate run h02 (same groups; out/h02, results/inwalker_prof.json)
        IW = json.load(open(f"{W}/results/inwalker_prof.json"))
        for key, (c, n) in {"stu": ("R0_S", "stu"), "da2_252": ("R0_S", "da2"), "supS": ("R0_S", "sup"),
                            "clip352": ("R0_S", "clip"), "vipl": ("R0_S", "vipl"), "clip160": ("R2_B", "clip"),
                            "supB": ("R2_B", "sup")}.items():
            ms = IW[c]["groups"][n]
            assert len(ms) == len(ng[key][0]), (key, len(ms), len(ng[key][0]))
            ng[key] = (ng[key][0], ms)
    # Q580 rungs R3 / R5: DA-V2 210x378 / 154x266 depth (vq-concurrent groups); in-walker group medians where measured
    # (vq-rt-gantt-hs: h04 for 154x266 = its da2s, g12 for 210x378), else vq-concurrent's isolated profiles
    for key, (f, n) in {"da2_154": ("/scratch2/dima/vq_rt_gantt/hs/results/prof_hs.json", "da2s"),
                        "da2_210": ("/scratch2/dima/vq_rt_gantt/hs/results/prof_r3.json", "da2m")}.items():
        ng[key] = (GR[key]["groups"], P[key])
        if os.environ.get("PROF", "inwalker") == "inwalker" and os.path.exists(f):
            ms = json.load(open(f))[n]
            assert len(ms) == len(ng[key][0]), (key, len(ms), len(ng[key][0]))
            ng[key] = (ng[key][0], ms)
    return ng


RUNG = {"R0": "clip352", "R2": "clip160", "R3": "clip160", "R5": "clip160"}      # segmentation per rung
DEPTH = {"R0": "da2_252", "R2": "da2_252", "R3": "da2_210", "R5": "da2_154"}      # depth per rung (Q580: + R3, R5)
SUPM = {"S": "supS", "B": "supB"}


def parse(cfg):
    r, f, s = cfg.split("_")
    return r, int(f), (None if s == "none" else (s[0], int(s[1:])))


def make_jobs(cfg, ng, nH=1):
    """jobs over nH hyperperiods: node, inst, rel, dl (absolute ms), preds (job indices), groups [(u0, u1, ms)], prio"""
    rung, fnav, sup = parse(cfg)
    J, idx = [], {}

    def add(node, key, inst, rel, dl, preds, prio):
        gr, ms = ng[key]
        J.append({"node": node, "inst": inst, "rel": rel, "dl": dl, "preds": preds, "prio": prio,
                  "groups": [(a, b, t) for (a, b), t in zip(gr, ms)]})
        idx[(node, inst)] = len(J) - 1
        return len(J) - 1
    Pn = 1000.0 / fnav
    for k in range(int(round(nH * H / Pn))):
        r = Pn * k
        a = add("da2", DEPTH[rung], k, r, r + Pn, [], 2)
        b = add("clip", RUNG[rung], k, r, r + Pn, [], 2)
        add("vipl", "vipl", k, r, r + Pn, [a, b], 2)
    for j in range(int(round(nH * H / 20.0))):
        add("stu", "stu", j, 20.0 * j, 20.0 * j + 20.0, [], 1)
    if sup:
        Ps = 1000.0 / sup[1]
        for k in range(int(round(nH * H / Ps))):
            add("sup", SUPM[sup[0]], k, Ps * k, Ps * k + Ps, [], 3 if sup[1] <= fnav else 2)
    return J


def sim_xpurt(J, horizon):
    """non-preemptive fixed-priority list schedule on one NPU with gap fitting -> [(job, g, start, ms)]"""
    nxt = [0] * len(J)
    done = [None] * len(J)
    lastend = [None] * len(J)
    prev_inst = {}
    order = {}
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
            cand.append((j["prio"], j["rel"], nxt[i] / len(j["groups"]), j["node"] != "da2", i))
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


def sim_base(J):
    """one lane per network: a job requests the NPU at max(release, preds done, previous instance done); the NPU is a
    FIFO mutex (arrival order), whole jobs, non-preemptive -> {job: (start, end)}"""
    prev_inst, order = {}, {}
    for i, j in enumerate(J):
        order.setdefault(j["node"], []).append(i)
    for n, L in order.items():
        for a, b in zip(L, L[1:]):
            prev_inst[b] = a
    end = {}
    res = {}
    t_npu = 0.0
    pending = set(range(len(J)))
    while pending:
        ready = []
        for i in pending:
            deps = list(J[i]["preds"]) + ([prev_inst[i]] if i in prev_inst else [])
            if all(d in end for d in deps):
                req = max([J[i]["rel"]] + [end[d] for d in deps])
                ready.append((req, i))
        req, i = min(ready)
        s = max(req, t_npu)
        # a job whose request comes later but before s cannot overtake: FIFO by request time
        d = sum(x[2] for x in J[i]["groups"])
        end[i] = s + d
        res[i] = (s, s + d)
        t_npu = s + d
        pending.remove(i)
    return res


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def metrics(J, endt, t_lo, t_hi):
    per = {}
    for i, j in enumerate(J):
        if not (t_lo <= j["rel"] < t_hi):
            continue
        resp = endt[i] - j["rel"]
        d = per.setdefault(j["node"], {"resp": [], "miss": 0})
        d["resp"].append(resp)
        d["miss"] += resp > (j["dl"] - j["rel"]) + 1e-6
    out = {}
    for n, d in per.items():
        out[n] = {"n": len(d["resp"]), "p50": round(pct(d["resp"], 0.5), 2), "p99": round(pct(d["resp"], 0.99), 2),
                  "max": round(max(d["resp"]), 2), "miss": d["miss"]}
    fr = sorted((j["rel"], endt[i]) for i, j in enumerate(J) if j["node"] == "vipl" and t_lo <= j["rel"] < t_hi)
    mx = area = span = 0.0
    for (r0, e0), (r1, e1) in zip(fr, fr[1:]):
        a0, a1 = e0 - r0, e1 - r0
        mx = max(mx, a1)
        area += (a0 + a1) / 2 * (e1 - e0)
        span += e1 - e0
    out["path_age"] = {"mean": round(area / span, 1) if span else None, "max": round(mx, 1)}
    return out


def util(cfg, ng):
    rung, fnav, sup = parse(cfg)
    u = fnav * (sum(ng[DEPTH[rung]][1]) + sum(ng[RUNG[rung]][1]) + sum(ng["vipl"][1])) / 1000 + 50 * sum(ng["stu"][1]) / 1000
    if sup:
        u += sup[1] * sum(ng[SUPM[sup[0]]][1]) / 1000
    return u


GRID = [f"{r}_{f}_{s}" for r in ("R0", "R2") for f in (10, 15, 20) for s in ("none", "S5", "S10", "B5", "B10")]


def cmd_model():
    ng = load_profiles()
    nH = 10
    R = {}
    for cfg in GRID:
        J = make_jobs(cfg, ng, nH)
        S = sim_xpurt(J, nH * H)
        endx = {}
        for i, g, s, d in S:
            endx[i] = max(endx.get(i, 0), s + d)
        B = sim_base(J)
        endb = {i: e for i, (s, e) in B.items()}
        R[cfg] = {"U": round(util(cfg, ng), 3), "xpurt": metrics(J, endx, 2 * H, nH * H),
                  "base": metrics(J, endb, 2 * H, nH * H)}
    os.makedirs(f"{W}/results", exist_ok=True)
    json.dump({"_comment": "MODELLED host screen (gen_hard.py model): PROF=" + os.environ.get("PROF", "inwalker") + " group profiles (inwalker = g1 gate run h02; iso = vq-concurrent prof_all + htp run --prof), no contention "
               "inflation; 10 hyperperiods of 200 ms, first 2 dropped", "groups": {k: [len(v[0]), round(sum(v[1]), 3)]
               for k, v in ng.items()}, "cfg": R}, open(f"{W}/results/model_{os.environ.get('PROF', 'inwalker')}.json", "w"), indent=1)
    L = ["| config | U (NPU) | arm | stu p99 / miss | nav (vipl) p50 / p99 ms / miss | path age mean / max ms | sup p50 / p99 / miss |",
         "|---|---|---|---|---|---|---|"]
    for cfg, r in R.items():
        for arm in ("xpurt", "base"):
            m = r[arm]
            s = m.get("sup")
            L.append(f"| {cfg} | {r['U']:.2f} | {arm} | {m['stu']['p99']} / {m['stu']['miss']}/{m['stu']['n']} | "
                     f"{m['vipl']['p50']} / {m['vipl']['p99']} / {m['vipl']['miss']}/{m['vipl']['n']} | "
                     f"{m['path_age']['mean']} / {m['path_age']['max']} | "
                     + (f"{s['p50']} / {s['p99']} / {s['miss']}/{s['n']}" if s else "-") + " |")
    open(f"{W}/results/model_table_{os.environ.get('PROF', 'inwalker')}.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print({k: [len(v[0]), round(sum(v[1]), 3)] for k, v in ng.items()})


# ---- board tables ----------------------------------------------------------------------------------------------
BASE_HART = {"da2": 16, "clip": 17, "vipl": 19, "stu": 20, "sup": 21}
BASE_PROXY = "16:7,17:6,19:5,20:4,21:3"


def node_list(J):
    seen, per = [], {}
    for j in J:
        if j["node"] not in seen:
            seen.append(j["node"])
            per[j["node"]] = j["dl"] - j["rel"]
    return [(n, n, per[n], per[n]) for n in seen]


def inst_pred(J, i, last_entry):
    same = [x for x in range(len(J)) if J[x]["node"] == J[i]["node"]]
    k = same.index(i)
    return [(last_entry[same[k - 1]], 0)] if k else [(last_entry[same[-1]], 1)]


def table_xpurt(path, J, epochs, warm, comment):
    S = sim_xpurt(J, H)
    first, last_entry = {}, {}
    for eid, (i, g, st_, d) in enumerate(S):
        last_entry[i] = eid
    ents = []
    pos = {(i, g): eid for eid, (i, g, _, _) in enumerate(S)}
    for eid, (i, g, st_, d) in enumerate(S):
        j = J[i]
        u0, u1, _ = j["groups"][g]
        rem = sum(x[2] for x in j["groups"][g:])
        preds = [(pos[(i, g - 1)], 0)] if g else [(last_entry[p], 0) for p in j["preds"]] + inst_pred(J, i, last_entry)
        ents.append(xt.Entry(id=eid, node=j["node"], inst=j["inst"], group=g, job=i, u0=u0, u1=u1, start=st_, dur=d,
                             rem=rem, rel=j["rel"], dl=j["dl"], root=(g == 0), cpus=[16], preds=preds))
    xt.write_table(path, H, epochs, warm, 0.0, node_list(J), len(J), ents, comment=comment)
    return max(s + d for _, _, s, d in S)


def table_base(path, J, epochs, warm, comment):
    ents = []
    for i, j in enumerate(J):
        u0, u1 = j["groups"][0][0], j["groups"][-1][1]
        d = sum(x[2] for x in j["groups"])
        ents.append(xt.Entry(id=i, node=j["node"], inst=j["inst"], group=0, job=i, u0=u0, u1=u1, start=j["rel"], dur=d,
                             rem=d, rel=j["rel"], dl=j["dl"], root=True, cpus=[BASE_HART[j["node"]]], preds=[]))
    le = {i: i for i in range(len(J))}
    for i, j in enumerate(J):
        ents[i].preds = [(p, 0) for p in j["preds"]] + inst_pred(J, i, le)
    xt.write_table(path, H, epochs, warm, 0.0, node_list(J), len(J), ents, comment=comment)


CLIPL = {"R0": "model clip@H hrun /home/arduino/xpurt_vq_kern_clip/clip/pk /home/arduino/xpurt_vq_kern_clip/clip/in1.bin",
         "R2": "model clip@H hrun /home/arduino/xpurt_vq_light/clip160_p4/pk /home/arduino/xpurt_vq_light/clip160_p4/in1.bin"}
CLIPL["R3"] = CLIPL["R5"] = CLIPL["R2"]
DEPL = {r: "model da2@H hrun /home/arduino/xpurt_vq_kern/da2/pk /home/arduino/xpurt_vq_kern/da2/in1.bin" for r in ("R0", "R2")}
DEPL["R3"] = "model da2@H hrun /home/arduino/xpurt_vq_light/da2_210x378/pk /home/arduino/xpurt_vq_light/da2_210x378/in1.bin"
DEPL["R5"] = "model da2@H hrun /home/arduino/xpurt_vq_conc/plans/da2_154x266/pk /home/arduino/xpurt_vq_conc/plans/da2_154x266/in1.bin"
SUPL = {"S": f"model sup@H hrun {LV}/sups2_224x308/pk {LV}/sups2_224x308/in1.bin",
        "B": f"model sup@H hrun {LV}/supb_224x308/pk {LV}/supb_224x308/in1.bin"}


def models_text(rung, sup):
    L = [f"# hard-smoke {rung} + support {sup}: flags as each plan was validated (vq_rt_gantt tabs/rt.models)",
         "env HTP_F16HMX=1 HTP_HOIST=1",
         "model stu@H hddpm /home/arduino/xpurt_vq_integ/m/ft3/pk /home/arduino/xpurt_vq_integ/m/ft3/win_ft3_ddpm2.bin "
         "/home/arduino/xpurt_vq_integ/m/ft3/sched_ft3_ddpm2.bin /home/arduino/xpurt_vq_integ/m/ft3/temb.bin",
         "env HTP_HOIST=", "env HTP_SDPA_HMX=1 HTP_BMM_HMX=1", DEPL[rung]]
    if sup:
        L.append(SUPL[sup])
    L += ["env HTP_SDPA_HMX= HTP_BMM_HMX=", CLIPL[rung],
          "env HTP_F16HMX= HTP_Q8X=0x40805f3 HTP_Q8V=4024574959 HTP_Q8ARENA_CUTS=21",
          "model vipl@H hrun /home/arduino/xpurt_vq_rt/models/vipl13/p13k /home/arduino/xpurt_vq_rt/models/vipl13/in1_k.bin",
          "env HTP_Q8X= HTP_Q8V= HTP_Q8ARENA_CUTS= HTP_F16HMX=1"]
    return "\n".join(L) + "\n"


def cmd_tabs(cfgs, epochs=60, warm=2):
    ng = load_profiles()
    os.makedirs(f"{W}/tabs", exist_ok=True)
    meta = json.load(open(f"{W}/tabs/planned.json")) if os.path.exists(f"{W}/tabs/planned.json") else {}
    for cfg in cfgs:
        rung, fnav, sup = parse(cfg)
        mf = f"{W}/tabs/{rung}_{sup[0] if sup else 'none'}.models"
        open(mf, "w").write(models_text(rung, sup[0] if sup else None))
        J = make_jobs(cfg, ng, 1)
        mk = table_xpurt(f"{W}/tabs/x_{cfg}.table", J, epochs, warm, f"hard-smoke {cfg}: XPU-RT list schedule (gap fitting), one NPU lane")
        table_base(f"{W}/tabs/b_{cfg}.table", J, epochs, warm, f"hard-smoke {cfg}: baseline, one NPU lane per network, whole jobs, NPU mutex")
        meta[cfg] = {"U": round(util(cfg, ng), 3), "xpurt_planned_end_ms": round(mk, 2), "fits_hyperperiod": mk <= H}
        print(cfg, meta[cfg])
    json.dump(meta, open(f"{W}/tabs/planned.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "model":
        cmd_model()
    else:
        cmd_tabs(sys.argv[2:])
