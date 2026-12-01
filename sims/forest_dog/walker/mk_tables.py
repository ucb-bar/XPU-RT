"""mk_tables.py WORKDIR: the three walker tables of the demo, written to WORKDIR/stage/tabs (200 frames, 2 warm-up).
  xpurt.table      the XPU-RT schedule of forest_dog_vq.json on HTP lane 16
  xpurt_y10.table  the XPU-RT schedule of forest_dog_vq_y10.json (YOLO deadline 10 ms) on HTP lane 16
  baseline.table   one HTP lane per network (16, 17, 19, 20), every job released with the frame: the HTP arbitrates, as
                   four independent processes calling QNN would
Every table adds the frame edges: ViPlanner instance k waits for CLIPSeg and Depth Anything V2 instance k."""
import json, os, sys
sys.path.insert(0, os.environ["VQ_TOOLS"])
import vq_tools as vt, mm_tools as mt  # noqa: E402

W = sys.argv[1]; EP, WARM = 200, 2
G = json.load(open(f"{W}/groups.json")); P = json.load(open(f"{W}/prof_iso.json"))
NODES = {"da2": "da2", "clipseg": "clip", "viplanner": "vipl", "yolo": "yolo"}
LANE = {"clipseg": 16, "da2": 17, "viplanner": 19, "yolo": 20}


def write(ents, S, out, comment):
    last = {}
    for e in ents:
        last[(e.node, e.inst)] = max(last.get((e.node, e.inst), -1), e.id)
    for e in ents:
        if e.group == 0:
            for ed in S["edges"]:
                if ed["to"] == e.node and (ed["from"], e.inst) in last:
                    e.preds.append((last[(ed["from"], e.inst)], 0))
    nl = [(n, NODES[n], v["period"], v["window_duration"]) for n, v in S["networks"].items()]
    mt.write_table(out, S["hyperperiod_ms"], EP, WARM, 0.0, nl, len({e.job for e in ents}), ents, comment=comment)
    print(os.path.basename(out), json.dumps(vt.predict(out)))


for spec, name in (("forest_dog_vq", "xpurt"), ("forest_dog_vq_y10", "xpurt_y10")):
    S = json.load(open(f"{W}/{spec}.json"))
    out = f"{W}/stage/tabs/{name}.table"
    ents = vt.sched_to_table(f"{W}/sched_{spec}.json", f"{W}/{spec}.json", G, NODES, out, EP, WARM)
    write(ents, S, out, f"forest_dog XPU-RT schedule sched_{spec}.json + frame edges")
S = json.load(open(f"{W}/forest_dog_vq.json"))
ents, njobs = [], 0
for node, v in S["networks"].items():
    gr = G[vt.resolve(G, NODES[node], "H")]["groups"]
    T, n = v["period"], v["num_instances"]
    base = len(ents)
    for inst in range(n):
        prev = (base + (inst - 1) * len(gr) + len(gr) - 1, 0) if inst else (base + (n - 1) * len(gr) + len(gr) - 1, 1)
        ents += mt.chain_entries(node, gr, [LANE[node]], job_base=njobs, eid_base=len(ents), inst=inst,
                                 durs=P[node]["H"]["1"], start=inst * T, period=T, D=v["window_duration"], prev_last=prev)
        njobs += 1
write(ents, S, f"{W}/stage/tabs/baseline.table", "forest_dog baseline: one HTP lane per network, released with the frame + frame edges")
