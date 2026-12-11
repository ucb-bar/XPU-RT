#!/usr/bin/env python3
"""vq-concurrent (2026-12-02): SmolVLA chunk events beside the forest_dog NPU chain on the VENTUNO Q (measurement A).

  gen_conc.py cuts      op-range groups: SmolVLA (hchunk units), CLIPSeg@160, DA-V2 210 / 154 (per-op DSP profile +
                        cut map from out/c02, out/c04); R0 networks keep proto5's groups (vq_rt tabs/groups_v4.json)
  gen_conc.py prof      rung models files + in-walker group-profile chain tables (tabs/)
  gen_conc.py tabs      event tables per rung x pattern x arm from the in-walker profile (tabs/ev/)

Arms
  xpurt : one NPU lane (hart 16), static time-triggered list schedule from a non-preemptive fixed-priority simulation
          at op-range-group granularity: YOLO (D10) > student (50 Hz) > perception chain > SmolVLA. A group starts only
          if it ends before the next release of a higher-priority job (gap fitting, as XPU-RT's proto5 solve leaves
          the student slots free); perception and student plans are the same with and without the event, so the event
          job only fills idle NPU time (the analytical light-percep model's assumption, here measured).
  base  : base5 form: one NPU lane per network (harts 16, 17, 19, 20, 21, SmolVLA 22), whole jobs released with the
          frame / event, NPU mutex in arrival order (per contiguous htp range: a chunk releases the NPU between its
          vision, prefix and step ranges).
Event patterns: single = one chunk per command, two commands per hyperperiod (t = 7 and 553 ms, two phases against
the 100 ms frame); burst = N chunks released together at t = 7 ms, run back to back (chunk k + 1 after chunk k).
"""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import json
import sys

W = f"{STUDY_ROOT}/vq_concurrent"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "runtime", "walker", "tools"))
import xw_table as xt  # noqa: E402

D = "/home/arduino/xpurt_vq_conc"
SV = "/home/arduino/vq/aocl/models/svla"
G4 = json.load(open(f"{STUDY_ROOT}/forest_dog_vq_dlm/vq_rt/tabs/groups_v4.json"))

PLANS = {   # model -> (models-file line, flags env lines before it)
    "clip352": "model clip@H hrun /home/arduino/xpurt_vq_kern_clip/clip/pk /home/arduino/xpurt_vq_kern_clip/clip/in1.bin",
    "clip160": "model clip@H hrun /home/arduino/xpurt_vq_light/clip160_p4/pk /home/arduino/xpurt_vq_light/clip160_p4/in1.bin",
    "da2_252": "model da2@H hrun /home/arduino/xpurt_vq_kern/da2/pk /home/arduino/xpurt_vq_kern/da2/in1.bin",
    "da2_210": f"model da2@H hrun {D}/plans/da2_210x378/pk {D}/plans/da2_210x378/in1.bin",
    "da2_154": f"model da2@H hrun {D}/plans/da2_154x266/pk {D}/plans/da2_154x266/in1.bin",
}
RUNGS = {"R0": ("clip352", "da2_252"), "R2": ("clip160", "da2_252"), "R3": ("clip160", "da2_210"), "R5": ("clip160", "da2_154")}


def models_text(rung, student=True):
    c, d = RUNGS[rung]
    L = [f"# vq-concurrent {rung}: proto4h builds (vq-dlm-resident) + light-percep rung plans + SmolVLA hchunk",
         "env HTP_F16HMX=1", "env HTP_SDPA_HMX= HTP_BMM_HMX=", PLANS[c], "env HTP_SDPA_HMX=1 HTP_BMM_HMX=1", PLANS[d]]
    if student:
        L += ["env HTP_HOIST=1",
              "model loco@H hddpm /home/arduino/vq/aocl/models/dlm/f16/pk /home/arduino/vq/aocl/models/dlm/win_5.bin "
              "/home/arduino/vq/aocl/models/dlm/sched_5.bin /home/arduino/vq/aocl/models/dlm/temb.bin", "env HTP_HOIST="]
    L += ["env HTP_SDPA_HMX= HTP_BMM_HMX= HTP_F16HMX= HTP_Q8X=0x40805f3 HTP_Q8V=4024574959 HTP_Q8ARENA_CUTS=21",
          "model vipl@H hrun /home/arduino/xpurt_vq_rt/models/vipl13/p13k /home/arduino/xpurt_vq_rt/models/vipl13/in1_k.bin",
          "env HTP_Q8X= HTP_Q8V= HTP_Q8ARENA_CUTS=",
          "model yolo@H hrun /home/arduino/xpurt_vq_rt/models/yolo_fd/fdy2 /home/arduino/xpurt_vq_rt/models/yolo_fd/eval.bin",
          "# SmolVLA: fp16 HMX plan; HTP_WPF=0 for its three graphs (the cross-op weight prefetch fails the prefix graph",
          "# with DSP status 0x80000402 on this skel; with it off: chunk 64.2 ms, cos median 0.9999987 vs fp32 on 35 obs)",
          "env HTP_F16HMX=1 HTP_WPF=0",
          f"model svla@H hchunk {SV}/f16/vision {SV}/f16/prefix {SV}/f16/step {SV}/obs_L6.bin {SV}/temb.bin 5",
          "env HTP_WPF="]
    return "\n".join(L) + "\n"


# ---- profiles and cuts -------------------------------------------------------------------------------------------
def profop(path):
    R = {}
    for ln in open(path):
        w = ln.split()
        if w and w[0] == "PROFOP":
            R.setdefault(w[1], []).append((int(w[2]), w[4], float(w[5])))
    return R


def cutmap(path):
    C = {}
    for ln in open(path):
        w = ln.split()
        if w and w[0] == "CUT":
            C[int(w[1])] = (int(w[3]), int(w[5]))
    return C


def balanced(ms, allowed, G):
    """cut positions (op indices, cut before op i) for G groups balanced by per-op time"""
    pre = [0.0]
    for x in ms:
        pre.append(pre[-1] + x)
    T, cuts, last = pre[-1], [], 0
    for k in range(1, G):
        cand = [i for i in allowed if i > last]
        if not cand:
            break
        b = min(cand, key=lambda i: abs(pre[i] - T * k / G))
        if b in cuts:
            continue
        cuts.append(b)
        last = b
    return cuts, pre


def op_groups(ops, cm, target_ms, step=None):
    ms = [x[2] for x in ops]
    allowed = [i for i in range(1, len(ops)) if cm[i][0] == 0]       # unsafe = 0 (the fused flag is advisory, as proto5's cuts)
    G = max(1, round(sum(ms) / target_ms))
    cuts, pre = balanced(ms, allowed, G)
    b = [0] + cuts + [len(ops)]
    return b, [round(pre[b[g + 1]] - pre[b[g]], 4) for g in range(len(b) - 1)]


def cmd_cuts():
    out = {}
    # light-percep rung networks (hrun: unit 0 = input glue, op i = unit 1 + i), ~1 ms groups like proto5
    ops = profop(f"{W}/out/c02/prof_clip160.txt")["graph"]
    b, est = op_groups(ops, cutmap(f"{W}/out/c04/cut_clip160.txt"), 1.0)
    out["clip160"] = {"groups": [[0 if g == 0 else 1 + b[g], 1 + b[g + 1]] for g in range(len(b) - 1)], "profop_ms": est, "ops": len(ops)}
    # DA-V2 210 / 154: the same graph as 252x448 (310 ops, identical cut map): proto5's cut indices
    for key, pf in (("da2_210", "c02/prof_da2_210x378.txt"), ("da2_154", "c02/prof_da2_154x266.txt")):
        ms = [x[2] for x in profop(f"{W}/out/{pf}")["graph"]]
        gr = G4["fine"]["da2@H"]["groups"]
        out[key] = {"groups": gr, "profop_ms": [round(sum(ms[max(0, u0 - 1):u1 - 1]), 4) for u0, u1 in gr], "ops": len(ms)}
    out["clip352"] = {"groups": G4["fine"]["clip@H"]["groups"]}
    out["da2_252"] = {"groups": G4["fine"]["da2@H"]["groups"]}
    out["vipl"] = {"groups": G4["fine"]["vipl@H"]["groups"]}
    out["yolo"] = {"groups": G4["whole"]["yolo@H"]["groups"]}
    out["loco"] = {"groups": G4["whole"]["loco@H"]["groups"]}
    # SmolVLA hchunk units: 0 VIN, vision ops 1..Nv, PIN, prefix ops, SINIT, 5 x (SPRE, step ops, SPOST); ~1.5 ms groups
    P = profop(f"{W}/out/c04/prof_svla.txt")
    nv, npf, ns = len(P["vision"]), len(P["prefix"]), len(P["step"])
    steps = 5
    base = {"vision": 1, "prefix": 2 + nv}
    gr, est = [], []
    for g in ("vision", "prefix"):
        ops = [(i, impl, ms) for i, impl, ms in P[g]]
        b, e = op_groups(ops, cutmap(f"{W}/out/c04/cut_svla_{g}.txt"), 1.5)
        for k in range(len(b) - 1):
            u0 = base[g] + b[k] if k else (0 if g == "vision" else base[g] - 1)
            gr.append([u0, base[g] + b[k + 1]])
            est.append(e[k])
    sops = P["step"]                                # PROFOP step: per step (print_prof divides by steps)
    b, e = op_groups(sops, cutmap(f"{W}/out/c04/cut_svla_step.txt"), 1.5)
    s0 = 3 + nv + npf
    for s in range(steps):
        bs = s0 + s * (ns + 2)                      # SPRE unit of step s; step op i = bs + 1 + i; SPOST = bs + 1 + ns
        for k in range(len(b) - 1):
            u0 = (bs if s else bs - 1) if k == 0 else bs + 1 + b[k]
            u1 = bs + 1 + b[k + 1] + (1 if k == len(b) - 2 else 0)
            gr.append([u0, u1])
            est.append(e[k])
    nu = s0 + steps * (ns + 2)
    assert gr[0][0] == 0 and gr[-1][1] == nu and all(gr[i][1] == gr[i + 1][0] for i in range(len(gr) - 1)), gr
    out["svla"] = {"groups": gr, "profop_ms": est, "units": nu, "ops": [nv, npf, ns]}
    out["svla_whole"] = {"groups": [[0, nu]]}
    json.dump(out, open(f"{W}/tabs/groups.json", "w"), indent=1)
    for k, v in out.items():
        print(k, len(v["groups"]), "groups", ("est sum %.2f max %.2f" % (sum(v["profop_ms"]), max(v["profop_ms"]))) if "profop_ms" in v else "")


# ---- in-walker profile tables ----------------------------------------------------------------------------------
def chain(node, gr, hart):
    ents = []
    for g, (u0, u1) in enumerate(gr):
        ents.append(xt.Entry(id=g, node=node, inst=0, group=g, job=0, u0=u0, u1=u1, start=0.0, dur=0.1, rem=0.1, rel=0.0,
                             dl=1e3, root=(g == 0), cpus=[hart], preds=[(g - 1, 0)] if g else []))
    ents[0].preds = [(len(gr) - 1, 1)]
    return ents


def prof_table(name, node, gr, epochs=12, warm=2):
    p = f"{W}/tabs/prof/{name}.txt"
    xt.write_table(p, 0.0, epochs, warm, 0.0, [(node, node, 0.0, 0.0)], 1, chain(node, gr, 16), comment=f"group profile {node}")
    return f"tabs/prof/{name}.txt"


def cmd_prof():
    os.makedirs(f"{W}/tabs/prof", exist_ok=True)
    GR = json.load(open(f"{W}/tabs/groups.json"))
    for r in RUNGS:
        open(f"{W}/tabs/{r}.models", "w").write(models_text(r))
        open(f"{W}/tabs/{r}ns.models", "w").write(models_text(r, student=False))
    lists = {}
    # job p1: R0 models: yolo, loco, vipl, clip352, da2_252 (fine + whole), svla fine + whole
    T = [prof_table("p_yolo", "yolo", GR["yolo"]["groups"]), prof_table("p_loco", "loco", GR["loco"]["groups"]),
         prof_table("p_vipl", "vipl", GR["vipl"]["groups"]), prof_table("p_clip352", "clip", GR["clip352"]["groups"]),
         prof_table("p_da2_252", "da2", GR["da2_252"]["groups"]), prof_table("p_svla", "svla", GR["svla"]["groups"], 8, 2),
         prof_table("p_svlaw", "svla", GR["svla_whole"]["groups"], 8, 2)]
    lists["R0"] = T
    lists["R2"] = [prof_table("p_clip160", "clip", GR["clip160"]["groups"])]
    lists["R3"] = [prof_table("p_da2_210", "da2", GR["da2_210"]["groups"])]
    lists["R5"] = [prof_table("p_da2_154", "da2", GR["da2_154"]["groups"])]
    json.dump(lists, open(f"{W}/tabs/prof/lists.json", "w"), indent=1)
    print(lists)


# ---- event tables ----------------------------------------------------------------------------------------------
PRIO = {"yolo": 0, "loco": 1, "da2": 2, "clip": 2, "vipl": 2, "svla": 3}
DL = {"yolo": 10.0, "loco": 20.0, "da2": 100.0, "clip": 100.0, "vipl": 100.0}
BASE_HART = {"da2": 16, "clip": 17, "vipl": 19, "yolo": 20, "loco": 21, "svla": 22}
BASE_PROXY = "16:7,17:6,19:5,20:4,21:3,22:2"
XPURT_PROXY = "16:7"


def node_groups(rung, P, GR):
    c, d = RUNGS[rung]
    return {"da2": (GR[d]["groups"], P[d]), "clip": (GR[c]["groups"], P[c]), "vipl": (GR["vipl"]["groups"], P["vipl"]),
            "yolo": (GR["yolo"]["groups"], P["yolo"]), "loco": (GR["loco"]["groups"], P["loco"]),
            "svla": (GR["svla"]["groups"], P["svla"])}


def make_jobs(H, events, student, ng):
    """jobs: dicts node, inst, rel, dl (absolute, ms in the hyperperiod), preds (job indices), groups [(u0, u1, ms)]"""
    J, idx = [], {}

    def add(node, inst, rel, dl, preds):
        gr, ms = ng[node]
        J.append({"node": node, "inst": inst, "rel": rel, "dl": dl, "preds": preds, "groups": [(a, b, t) for (a, b), t in zip(gr, ms)]})
        idx[(node, inst)] = len(J) - 1
        return len(J) - 1
    for k in range(int(round(H / 100))):
        r = 100.0 * k
        add("yolo", k, r, r + DL["yolo"], [])
        a, b = add("da2", k, r, r + 100, []), add("clip", k, r, r + 100, [])
        add("vipl", k, r, r + 100, [a, b])
    if student:
        for j in range(int(round(H / 20))):
            add("loco", j, 20.0 * j, 20.0 * j + 20, [idx[("loco", j - 1)]] if j else [])
    n = 0
    for t, nch in events:
        for c in range(nch):
            add("svla", n, t, H, [idx[("svla", n - 1)]] if c else [])
            n += 1
    return J


def sim_xpurt(J, H, alpha=0.05, beta=0.1):
    """non-preemptive fixed-priority list schedule on one NPU with gap fitting (see module doc). -> [(job, g, start, ms)]"""
    nxt = [0] * len(J)                  # next group per job
    done = [None] * len(J)              # completion time per job
    lastend = [None] * len(J)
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
            if lastend[i] is not None and lastend[i] > t + 1e-9:
                continue
            frac = nxt[i] / len(j["groups"])
            cand.append((PRIO[j["node"]], frac, j["node"] != "da2", i))
        cand.sort()
        chosen = None
        for pr, _, _, i in cand:
            d = J[i]["groups"][nxt[i]][2]
            if pr <= 1:
                chosen = i
                break
            nh = min([j["rel"] for j in J if PRIO[j["node"]] < pr and j["rel"] > t + 1e-9] + [H + J[0]["rel"]])
            need = d * (1 + alpha) + beta if J[i]["node"] == "svla" else d
            if t + need <= nh + 1e-9:
                chosen = i
                break
        if chosen is None:
            nr = [r for r in rels if r > t + 1e-9] + [x for x in (lastend[i] for i in range(len(J))) if x is not None and x > t + 1e-9]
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


def node_list(J, H):
    seen = []
    for j in J:
        if j["node"] not in seen:
            seen.append(j["node"])
    per = {"svla": H, "loco": 20.0}
    return [(n, n, per.get(n, 100.0), DL.get(n, H)) for n in seen]


def inst_edges(J, i, last_entry, njob_of):
    """instance order: first group of (node, k) after the last group of (node, k-1) (eoff 0), or of the node's last
    instance in the previous epoch (eoff 1)"""
    j = J[i]
    same = [x for x in range(len(J)) if J[x]["node"] == j["node"]]
    k = same.index(i)
    return [(last_entry[same[k - 1]], 0)] if k else [(last_entry[same[-1]], 1)]


def table_xpurt(path, J, H, epochs, warm, comment):
    S = sim_xpurt(J, H)
    first, last_entry = {}, {}
    ents = []
    for eid, (i, g, st, d) in enumerate(S):
        if g == 0:
            first[i] = eid
        last_entry[i] = eid
    for eid, (i, g, st, d) in enumerate(S):
        j = J[i]
        u0, u1, _ = j["groups"][g]
        rem = sum(x[2] for x in j["groups"][g:])
        preds = [(eid - 1 if False else [e for e, (ii, gg, _, _) in enumerate(S) if ii == i and gg == g - 1][0], 0)] if g else []
        if g == 0:
            preds = [(last_entry[p], 0) for p in j["preds"]] + inst_edges(J, i, last_entry, None)
        ents.append(xt.Entry(id=eid, node=j["node"], inst=j["inst"], group=g, job=i, u0=u0, u1=u1, start=st, dur=d, rem=rem,
                             rel=j["rel"], dl=j["dl"], root=(g == 0), cpus=[16], preds=preds))
    xt.write_table(path, H, epochs, warm, 0.0, node_list(J, H), len(J), ents, comment=comment)
    plan = {}
    for i, j in enumerate(J):
        ends = [st + d for ii, g, st, d in S if ii == i]
        plan[f"{j['node']}:{j['inst']}"] = {"rel": j["rel"], "end": max(ends), "resp": max(ends) - j["rel"]}
    busy = sum(d for _, _, _, d in S)
    return plan, busy


def table_base(path, J, H, epochs, warm, comment):
    ents = []
    for i, j in enumerate(J):
        u0, u1 = j["groups"][0][0], j["groups"][-1][1]
        d = sum(x[2] for x in j["groups"])
        ents.append(xt.Entry(id=i, node=j["node"], inst=j["inst"], group=0, job=i, u0=u0, u1=u1, start=j["rel"], dur=d, rem=d,
                             rel=j["rel"], dl=j["dl"], root=True, cpus=[BASE_HART[j["node"]]], preds=[]))
    last_entry = {i: i for i in range(len(J))}
    for i, j in enumerate(J):
        ents[i].preds = [(p, 0) for p in j["preds"]] + inst_edges(J, i, last_entry, None)
    xt.write_table(path, H, epochs, warm, 0.0, node_list(J, H), len(J), ents, comment=comment)


PATTERNS = {"single": (1000.0, [(7.0, 1), (553.0, 1)]), "burst": (1000.0, [(7.0, 4)]), "none": (1000.0, [])}


def cmd_tabs():
    os.makedirs(f"{W}/tabs/ev", exist_ok=True)
    P = json.load(open(f"{W}/tabs/prof_all.json"))
    P["svla"] = P.pop("svla")
    GR = json.load(open(f"{W}/tabs/groups.json"))
    meta = {}
    for rung in RUNGS:
        ng = node_groups(rung, P, GR)
        for pat, (H, ev) in PATTERNS.items():
            for st in (True, False):
                if not st and pat == "burst":
                    continue
                J = make_jobs(H, ev, st, ng)
                tag = f"{rung}{'' if st else 'ns'}_{pat}"
                epochs, warm = 21, 1
                plan, busy = table_xpurt(f"{W}/tabs/ev/x_{tag}.table", J, H, epochs, warm,
                                         f"vq-concurrent {tag}: XPU-RT list schedule (gap fitting), one NPU lane")
                table_base(f"{W}/tabs/ev/b_{tag}.table", J, H, epochs, warm,
                           f"vq-concurrent {tag}: baseline, one NPU lane per network, whole jobs, NPU mutex")
                sv = {k: v for k, v in plan.items() if k.startswith("svla")}
                meta[tag] = {"H": H, "events": ev, "student": st, "planned_npu_busy_ms": round(busy, 2), "planned_svla": sv,
                             "planned_vipl_resp_max": max(v["resp"] for k, v in plan.items() if k.startswith("vipl")),
                             "planned_loco_resp_max": max([v["resp"] for k, v in plan.items() if k.startswith("loco")] + [0])}
                print(tag, "busy %.1f ms/%g" % (busy, H), "svla planned resp", [round(v["resp"], 1) for v in sv.values()],
                      "vipl max %.1f loco max %.2f" % (meta[tag]["planned_vipl_resp_max"], meta[tag]["planned_loco_resp_max"]))
    json.dump(meta, open(f"{W}/tabs/ev/planned.json", "w"), indent=1)


if __name__ == "__main__":
    {"cuts": cmd_cuts, "prof": cmd_prof, "tabs": cmd_tabs}[sys.argv[1]]()
