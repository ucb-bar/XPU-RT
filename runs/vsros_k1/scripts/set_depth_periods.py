#!/usr/bin/env python3
"""A23 on K1: write depth_contended's periods.   set_depth_periods.py <spec> <mode: wl|k|a23>
wl  = the declared wl_sweep period (359.972 ms; from <spec>.unscaled, the A1 spec)
k   = A14's x k rescale, k = L224 / L128 (L128 = trained SKIPS=1 net at 128, a8_fd128) -- recorded for feasibility only
a23 = 1.25 x the measured isolated width-1 latency of the trained FastDepth-224 int8 build on the configuration's
      fastest engine (K1 profile gen_k1c_a8; every K1 configuration includes cluster 0, the fastest) -- PREDECLARE A23
H (A1) unchanged; num_instances = ceil(H / period - 1e-9)."""
import csv, glob, json, math, shutil, sys, os
spec, mode = sys.argv[1:3]
base = spec + ".unscaled"
if not os.path.exists(base):
    shutil.copy(spec, base)
d = json.load(open(base))
def L(root):
    return min(sum(float(r["mean_time"]) for r in csv.DictReader(open(g[0])))
               for c in ("c0", "c1") for g in [glob.glob(f"{root}/rvv_x60_{c}/spacemit_x60/fastdepth/fastdepth.int8/*/topo_0/results.csv")] if g)
L224 = L(f"/scratch2/dima/vsros_sweep/k1/xpurt/{os.environ.get('GEN', 'gen_k1c_a8')}/profile")
L128 = L("/scratch2/dima/vsros_sweep/k1/a8_fd128/profile")
H = d["horizon_ms"]
for n, e in d["networks"].items():
    if "period" not in e:
        continue
    P0 = e["period"]
    P = {"wl": P0, "k": round(P0 * L224 / L128, 3), "a23": round(1.25 * L224, 3)}[mode]
    e["period"] = P; e["window_duration"] = P; e["num_instances"] = math.ceil(H / P - 1e-9)
note = {"wl": "declared wl_sweep period (A1)", "k": f"A14 x k, k = L224/L128 = {L224:.3f}/{L128:.3f} = {L224/L128:.4f} (feasibility record only)",
        "a23": f"PREDECLARE A23: period = 1.25 x FastDepth-224 latency on the fastest engine (K1 cluster 0, width 1, {L224:.3f} ms) = {round(1.25*L224,3)} ms"}[mode]
d["horizon_note"] += " | depth_contended period: " + note
json.dump(d, open(spec, "w"), indent=1)
print(mode, ",".join(f"{n}:{e.get('period')}x{e['num_instances']}" for n, e in d["networks"].items()))
