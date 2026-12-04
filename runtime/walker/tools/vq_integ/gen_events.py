#!/usr/bin/env python3
"""vq-integ: language-event tables (aperiodic SmolVLA chunk beside the forest_dog frame).

  gen_events.py BASE.table OUT.table FRAMES R1[,R2...] [--burst K] [--slack-only]

The solved 100 ms table is replicated over FRAMES frames (H_ev = FRAMES x 100 ms; per-node instance chains and frame
edges kept), then SmolVLA chunks (vq-concurrent's 41 op-range groups of the hchunk, in-walker profile, model svla@H)
are released at R1, R2, ... ms: each chunk's groups are placed in order into the NPU's planned idle gaps from its
release (a group only where it fits whole before the next planned NPU group: the periodic plan never moves, the chunk
only uses NPU slack). With --burst K, K chunks are released together at each R and run back to back. Group 0 of every
chunk is time-gated at its release; the walker runs the rest work-conserving in list order."""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import json
import sys
W = f"{STUDY_ROOT}/vq_integ"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))                  # runtime/walker/tools
import xw_table as xt  # noqa: E402

base, out, F = sys.argv[1], sys.argv[2], int(sys.argv[3])
R = [float(x) for x in sys.argv[4].split(",")]
K = int(sys.argv[sys.argv.index("--burst") + 1]) if "--burst" in sys.argv else 1
T = xt.read_table(base)
H = T["hyper_ms"]
nodes = [(n["name"], n["model"], n["period_ms"], n["deadline_ms"]) for n in T["nodes"]]
ninst = {}
for e in T["ents"]:
    ninst[e["node"]] = max(ninst.get(e["node"], 0), e["inst"] + 1)
ents, jobs = [], {}
idmap = {}
for f in range(F):
    for e in T["ents"]:
        idmap[(f, e["id"])] = len(idmap)
for f in range(F):
    for e in T["ents"]:
        nm = nodes[e["node"]][0]
        inst = e["inst"] + f * ninst[e["node"]]
        jk = (nm, inst)
        jobs.setdefault(jk, len(jobs))
        preds = []
        for p, o in e["preds"]:
            if o == 0:
                preds.append((idmap[(f, p)], 0))
            else:
                preds.append((idmap[(f - 1, p)], 0) if f > 0 else (idmap[(F - 1, p)], 1))
        ents.append(xt.Entry(id=idmap[(f, e["id"])], node=nm, inst=inst, group=e["group"], job=jobs[jk], u0=e["u0"], u1=e["u1"],
                             start=e["start"] + f * H, dur=e["dur"], rem=e["rem"], rel=e["rel"] + f * H, dl=e["dl"] + f * H,
                             root=bool(e["root"]), cpus=e["cpus"], preds=preds))
nodes = [(n, m, p * 0 + (F * H if p else 0.0), d) if False else (n, m, p, d) for n, m, p, d in nodes]
# NPU busy intervals of the plan (hart 16)
busy = sorted((e.start, e.start + e.dur) for e in ents if 16 in e.cpus)
GC = json.load(open(f"{STUDY_ROOT}/vq_concurrent/tabs/groups.json"))
PC = json.load(open(f"{STUDY_ROOT}/vq_concurrent/tabs/prof_all.json"))
sg = GC["svla"]["groups"] if isinstance(GC["svla"], dict) else GC["svla"]
sd = PC["svla"]
assert len(sg) == len(sd)
HE = F * H
eps = 0.05


def fit(t, d):
    """earliest start >= t of a length-d slot that overlaps no busy interval (and the planned chunk groups)"""
    while True:
        clash = [b for b in busy if b[0] < t + d + eps and b[1] + eps > t]
        if not clash:
            return t
        t = max(b[1] for b in clash) + eps


nchunk = 0
prev_last = None
first_ids = []
for r in R:
    for k in range(K):
        t = r
        last = None
        for g, ((u0, u1), d) in enumerate(zip(sg, sd)):
            t = fit(t, d)
            if t + d > HE:
                raise SystemExit(f"chunk at {r} does not finish inside the {HE} ms event period")
            eid = len(ents)
            pr = [(last, 0)] if last is not None else []
            if g == 0 and prev_last is not None:
                pr.append((prev_last, 0))
            ents.append(xt.Entry(id=eid, node="svla", inst=nchunk, group=g, job=len(jobs) + nchunk, u0=u0, u1=u1, start=t, dur=d,
                                 rem=sum(sd[g:]), rel=r, dl=HE, root=(g == 0), cpus=[16], preds=pr))
            busy.append((t, t + d)); busy.sort()
            if g == 0:
                first_ids.append(eid)
            last = eid
            t += d
        print(f"chunk {nchunk} release {r} ms: planned end {t:.2f} ms, planned response {t - r:.2f} ms")
        prev_last = last
        nchunk += 1
ents[first_ids[0]].preds.append((prev_last, 1))   # chunk 0 of the next event period after the last chunk
nodes.append(("svla", "svla", HE, HE))
xt.write_table(out, HE, int(round(20000 / HE)) + 2, 2, 0.0, nodes, len(jobs) + nchunk, ents,
               comment=f"vq-integ language event: {base} x {F} frames + SmolVLA chunks at {R} ms (burst {K}), NPU gap fill")
