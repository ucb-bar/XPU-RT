#!/usr/bin/env python3
"""vq-integ: summary of the perception-makespan solves: CP-SAT status, makespan, placement per network / group, student
instances, and the resource-critical path (the chain of back-to-back ops on one device that ends at the makespan)."""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import json
import re
import sys
W = f"{STUDY_ROOT}/vq_integ/solve"


def load(v, s):
    d = json.load(open(f"{W}/{v}/sched_{s}.json"))["dispatches"]
    ops = []
    for k, x in d.items():
        a = float(x["start_time"]); ops.append(dict(job=x["job_name"], g=int(k.rsplit("_dispatch_", 1)[1]), st=a, en=a + float(x["duration"]),
                                                   hw=x["hardware_target"]))
    return ops


def crit(ops, ms):
    """walk back from the last perception op: predecessor = the op ending at its start on the same device (resource) or
    its graph predecessor ending at its start (data)"""
    per = [o for o in ops if not o["job"].startswith("loco")]
    cur = max(per, key=lambda o: o["en"])
    path = [cur]
    while cur["st"] > 1e-3:
        cand = [o for o in ops if abs(o["en"] - cur["st"]) < 0.02 and o is not cur]
        if not cand:
            break
        same = [o for o in cand if set(o["hw"].split("+")) & set(cur["hw"].split("+"))]
        cur = (same or cand)[0]
        path.append(cur)
    return path[::-1]


for v in sys.argv[1:]:
    for s in ("cpsat", "auto"):
        try:
            ops = load(v, s)
        except FileNotFoundError:
            continue
        log = open(f"{W}/{v}/solve_{s}.log").read()
        st = re.findall(r"cpsat: status=(\w+) objective=([\d.]+) ms bound=([\d.]+) ms wall=([\d.]+)s", log)
        algo = re.findall(r"-> (\w+)\s+misses", log)
        per = [o for o in ops if not o["job"].startswith("loco")]
        ms = max(o["en"] for o in per)
        pl = {}
        for o in sorted(ops, key=lambda o: (o["job"], o["g"])):
            n = o["job"]
            pl.setdefault(n, []).append(o["hw"].split("#")[0] + ("" if "+" not in o["hw"] else "x%d" % (o["hw"].count("+") + 1)))
        summ = {n: (sorted(set(h)) if len(h) > 1 else h[0]) for n, h in pl.items()}
        print(f"== {v} {s}: perception makespan {ms:.2f} ms", f"CP-SAT {st[-1]}" if st else f"auto picked {algo}")
        print("   placement:", summ)
        path = crit(ops, ms)
        segs = []
        for o in path:
            k = (o["job"], o["hw"])
            if segs and segs[-1][0] == k:
                segs[-1][2] = o["en"]; segs[-1][3] += 1
            else:
                segs.append([k, o["st"], o["en"], 1])
        print("   critical path:", " -> ".join(f"{k[0]}[{n} grp {a:.1f}-{b:.1f} {k[1]}]" for k, a, b, n in segs))
