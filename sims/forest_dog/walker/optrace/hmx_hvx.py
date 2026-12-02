"""hmx_hvx.py OPTDIR [OUT_JSON]: HMX / HVX occupancy of each forest_dog NPU network, from the QNN HTP optrace traces
OPTDIR/trace_<m>.json and trace_<m>_runtrace.json (view.sh). The NPU clock comes from the runtrace's Graph Execute."""
import json, os, sys
O = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, "hmx_hvx.json")
NETS = ["yolo", "vipl", "dlm", "da2", "clip"]
def union(iv):
    iv = sorted(iv); out = []
    for s, e in iv:
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out
def length(u): return sum(e - s for s, e in u)
def inter(a, b):
    i = j = 0; t = 0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e: t += e - s
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    return t
R = {}
for m in NETS:
    ev = json.load(open(f"{O}/trace_{m}.json"))["traceEvents"]
    rt = json.load(open(f"{O}/trace_{m}_runtrace.json"))["traceEvents"]
    ge = [e for e in rt if e["name"] == "Graph Execute"][0]["args"]
    ghz = (ge["stat_end_cycles"] - ge["stat_start_cycles"]) / ((ge["stat_end_ticks"] - ge["stat_start_ticks"]) / 19.2e6) / 1e9
    X = [e for e in ev if e.get("ph") == "X" and e["pid"] == 0 and e["tid"] in (256, 512, 513, 514, 515)]
    hmx = union([(e["ts"], e["ts"] + e["dur"]) for e in X if e["tid"] == 256])
    hvx_t = {t: union([(e["ts"], e["ts"] + e["dur"]) for e in X if e["tid"] == t]) for t in (512, 513, 514, 515)}
    hvx = union([iv for u in hvx_t.values() for iv in u])
    span = max(e["ts"] + e["dur"] for e in X) - min(e["ts"] for e in X)
    c2ms = 1 / (ghz * 1e6)
    both = inter(hmx, hvx)
    R[m] = dict(ghz=round(ghz, 3), span_ms=span * c2ms, hmx_ms=length(hmx) * c2ms, hvx_ms=length(hvx) * c2ms,
                both_ms=both * c2ms, hmx_only_ms=(length(hmx) - both) * c2ms, hvx_only_ms=(length(hvx) - both) * c2ms,
                idle_ms=(span - length(union(hmx + hvx))) * c2ms,
                hvx_threads_avg=sum(length(u) for u in hvx_t.values()) / max(1, length(hvx)),
                ops={"hmx": sum(1 for e in X if e["tid"] == 256), "hvx": sum(1 for e in X if e["tid"] != 256)},
                graph_execute_ms=ge["summary_time_us"] / 1000)
    R[m] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R[m].items()}
json.dump(R, open(OUT, "w"), indent=1)
for m, r in R.items(): print(m, r)
