#!/usr/bin/env python3
"""Per node placement summary of a solved schedule: CPU sets used (count of dispatches per set), planned job span."""
import json, sys, collections, re
sys.path.insert(0, "/scratch2/dima/xpurt_memctn/XPU-RT/xpu-rt")
from memctn_sched import machine_cpu, node_of_job
def summ(p):
    D = json.load(open(p))["dispatches"]; out = {}
    by = collections.defaultdict(list)
    for k, v in D.items():
        by[node_of_job(v["job_name"])].append(v)
    for n, L in sorted(by.items()):
        c = collections.Counter()
        for v in L:
            cp = sorted(machine_cpu(m) for m in v["hardware_target"].split("+"))
            c[("X" if cp[0] < 8 else "A") + f"{cp[0]}-{cp[-1]}" if len(cp) > 1 else ("X" if cp[0] < 8 else "A") + str(cp[0])] += 1
        jobs = collections.defaultdict(list)
        for v in L: jobs[v["job_name"]].append((v["start_time"], v["start_time"] + v["duration"]))
        spans = [max(e for _, e in J) - min(s for s, _ in J) for J in jobs.values()]
        out[n] = (dict(c.most_common()), round(sum(spans) / len(spans), 1))
    return out
for p in sys.argv[1:]:
    print(p.split("/")[-1], json.dumps(summ(p)))
