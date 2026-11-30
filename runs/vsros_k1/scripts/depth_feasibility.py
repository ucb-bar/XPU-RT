#!/usr/bin/env python3
"""A14 depth_contended rule on K1.   depth_feasibility.py <cell> <solve_log> <spec>
Infeasible = the CP-SAT warm-best plan has planned periodic misses > 0, or no schedule (fallback counts as a plan; its
misses are read from the same log line). Then every period of the cell is multiplied by k = L224 / L128, L = fastdepth's
fastest width-1 isolated latency on the K1 (L224 from gen_k1c_a8, L128 from the trained net at 128 measured alongside (a8_fd128)), H is
unchanged (it depends only on the aperiodic yolov8_nano_sc), num_instances = ceil(H / period - 1e-9). Prints FEASIBLE or
RESCALED k=...; rewrites the spec in place when rescaling (the original kept as <spec>.unscaled)."""
import csv, glob, json, math, re, shutil, sys
cell, log, spec = sys.argv[1:4]
txt = open(log, errors="replace").read() if log != "-" else ""
m = re.findall(r"cpsat: makespan=[\d.]+ ms .*?periodic window misses=(\d+)", txt)
nosched = (not m) or "NO_SCHEDULE" in txt
miss = int(m[-1]) if m else None
if not nosched and miss == 0:
    print(f"{cell} FEASIBLE planned_misses=0"); sys.exit(0)
def L(root, q="int8"):
    v = []
    for c in ("c0", "c1"):
        g = glob.glob(f"{root}/rvv_x60_{c}/spacemit_x60/fastdepth/fastdepth.{q}/*/topo_0/results.csv")
        if g:
            v.append(sum(float(r["mean_time"]) for r in csv.DictReader(open(g[0]))))
    return min(v)
# L224: the solver profile (gen_k1c_a8); L128: the TRAINED SKIPS=1 net at 128, measured once alongside (a8_fd128,
# profile_fd128.sh), not the old untrained 128 build.
# Q366 (Dima, option a; amendment pre-declared by the FireSim agent, number pending in PREDECLARE): when the cell is
# infeasible at its declared periods, every period = 1.25 x the measured FastDepth-224 latency on the target
# (fastest width-1 isolated profile, gen_k1c_a8). Replaces A14's k = L224/L128 on K1 (k = 2.309 gave 831 ms < 857 ms).
L224 = L("/scratch2/dima/vsros_sweep/k1/xpurt/gen_k1c_a8/profile")
newP = round(1.25 * L224, 3)
d = json.load(open(spec)); shutil.copy(spec, spec + ".unscaled")
H = d["horizon_ms"]
for n, e in d["networks"].items():
    if "period" in e:
        e["period"] = newP; e["window_duration"] = e["period"]
        e["num_instances"] = math.ceil(H / e["period"] - 1e-9)
d["horizon_note"] += f" | infeasible at the declared periods (planned misses {miss}, no_schedule={nosched}); Q366 rule: every period = 1.25 x FastDepth-224 latency on the K1 ({L224:.3f} ms) = {newP} ms"
json.dump(d, open(spec, "w"), indent=1)
print(f"{cell} RESCALED Q366 period={newP} (1.25 x L224 {L224:.3f}) planned_misses={miss} no_schedule={nosched} periods=" + ",".join(f"{n}:{e.get('period')}x{e['num_instances']}" for n, e in d["networks"].items()))
