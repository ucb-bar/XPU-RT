#!/usr/bin/env python3
"""Collect the arbiter K1 latency jobs (arb/k1lat_jobs.txt) into results/bench_k1_arb.jsonl (bench format)."""
import json, re, subprocess
ids = re.findall(r"[0-9a-f]{6}", open("/scratch2/dima/vsros_sweep/a7_riscv/arb/k1lat_jobs.txt").read())
out = open("/scratch2/dima/vsros_sweep/a7_riscv/results/bench_k1_arb.jsonl", "w"); n = 0
for j in ids:
    log = open(f"/scratch2/sam/arbiter/boards/k1/logs/{j}.out").read().split("\n"); cur = None
    for l in log:
        if l.startswith("JOB "): cur = l.split()[1:4]
        elif cur and l.startswith("A7C"):
            kv = dict(x.split("=", 1) for x in l.split()[1:] if "=" in x)
            r = dict(model=cur[0], variant=cur[1], rt=cur[2], board="k1", source=f"arbiter job {j}",
                     status="ok" if kv.get("status") == "ok" else "FAILED " + l[:120])
            if r["status"] == "ok": r.update(median_ms=float(kv["median_ms"]), p10_ms=float(kv["p10_ms"]), p90_ms=float(kv["p90_ms"]))
            out.write(json.dumps(r) + "\n"); n += 1; cur = None
        elif cur and ("terminate" in l or "what" in l):
            out.write(json.dumps(dict(model=cur[0], variant=cur[1], rt=cur[2], board="k1", status="FAILED " + l[:120])) + "\n"); n += 1; cur = None
print(n, "rows")
