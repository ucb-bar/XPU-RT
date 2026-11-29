#!/usr/bin/env python3
"""A7 candidate bench on the K1 (C++ a7bench_c; python on the K1 has no ORT binding). Serial use: idle gate
(idle_k1.sh: every hart < 20 % over 2 s) before each hold, ps snapshot after; holds <= ~200 s.
  k1bench_drive.py <jobs.txt> <res.jsonl>
Accuracy is computed here from the fetched outputs against the fp32 PyTorch reference (<m>.data.npz)."""
import json, os, subprocess, sys, time
import numpy as np
jobs = [tuple(l.split()) for l in open(sys.argv[1]) if l.strip()]; res = sys.argv[2]
RD = "/root/dima_vsros_a7_k1"; ON = "/scratch2/dima/vsros_sweep/a7_riscv/onnx"; LT = "/scratch2/dima/vsros_sweep/a7_riscv/results/k1_bench_out"
os.makedirs(LT, exist_ok=True)
def done():
    return {(r["model"], r["variant"], r["rt"]) for r in map(json.loads, open(res))} if os.path.exists(res) else set()
tries = {}
while True:
    todo = [j for j in jobs if j not in done() and tries.get(j, 0) < 2]
    if not todo: break
    sh = ["#!/bin/bash", f"cd {RD}/onnx", "T0=$(date +%s)", "rm -f ../res/hold.txt"]
    for m, v, rt in todo:
        tries[(m, v, rt)] = tries.get((m, v, rt), 0) + 1
        sh.append(f"[ $(( $(date +%s) - T0 )) -lt 200 ] && {{ echo \"JOB {m} {v} {rt}\"; timeout 100 ../board/a7bench_c {m}.{v}.onnx {rt} k1 {m}.held.bin 8 {m}.calib.bin ../res/{m}.{v}.{rt}.out 2>&1 | grep -E 'A7C|terminate|what|rror' | tail -3; echo \"RC $?\"; }} >> ../res/hold.txt")
    sh.append("ps -eo pid,user,pcpu,comm --sort=-pcpu | sed -n 2,6p > ../res/hold.ps")
    open("/tmp/claude-1172/k1hold.sh", "w").write("\n".join(sh) + "\n")
    subprocess.run(["scp", "-q", "/tmp/claude-1172/k1hold.sh", f"k1:{RD}/res/hold.sh"], check=True)
    t0 = time.time()
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", "k1", f"{RD}/idle_k1.sh && timeout 280 bash {RD}/res/hold.sh; cat {RD}/res/hold.ps"], capture_output=True, text=True)
    hold = time.time() - t0
    if p.returncode != 0 and "idle" not in p.stdout:
        print("hold refused", p.stderr[-200:], flush=True)
        for j in todo: tries[j] -= 1
        time.sleep(60); continue
    bad = [l for l in p.stdout.splitlines()[1:] if len(l.split()) >= 4 and float(l.split()[2]) > 20 and l.split()[3] not in ("a7bench_c", "ps", "bash", "sshd-session")]
    txt = subprocess.run(["ssh", "k1", f"cat {RD}/res/hold.txt"], capture_output=True, text=True).stdout
    cur = None; recs = []
    for l in txt.splitlines():
        if l.startswith("JOB "): cur = dict(zip(("model", "variant", "rt"), l.split()[1:])); cur["lines"] = []; recs.append(cur)
        elif cur is not None: cur["lines"].append(l)
    out = []
    for c in recs:
        m, v, rt = c["model"], c["variant"], c["rt"]
        line = [l for l in c["lines"] if l.startswith("A7C")]
        r = dict(model=m, variant=v, rt=rt, board="k1", ts=time.strftime("%FT%T"))
        if line and "status=ok" in line[0]:
            kv = dict(x.split("=", 1) for x in line[0].split()[1:] if "=" in x)
            subprocess.run(["scp", "-q", f"k1:{RD}/res/{m}.{v}.{rt}.out", f"{LT}/"], check=False)
            y = np.fromfile(f"{LT}/{m}.{v}.{rt}.out", dtype=np.float32).astype(np.float64)
            z = np.load(f"{ON}/{m}.data.npz"); refs = z["refs"].reshape(8, -1).astype(np.float64)
            if y.size != refs.size:
                r["status"] = f"FAILED output size {y.size} != {refs.size}"
            else:
                y = y.reshape(8, -1)
                rl = [float(np.linalg.norm(y[i] - refs[i]) / max(np.linalg.norm(refs[i]), 1e-30)) for i in range(8)]
                r.update(status="ok", rel_l2=rl, rel_l2_mean=float(np.mean(rl)), max_abs_max=float(np.abs(y - refs).max()),
                         nan=bool(kv["nan"] != "0" or not np.isfinite(y).all()), median_ms=float(kv["median_ms"]),
                         p10_ms=float(kv["p10_ms"]), p90_ms=float(kv["p90_ms"]), n_threads=int(kv["threads"]), affinity=kv["affinity"])
        elif any("RC" in l for l in c["lines"]):
            r["status"] = "FAILED " + " | ".join(l for l in c["lines"] if not l.startswith("RC"))[:300]
        else:
            continue
        out.append(r)
    if bad:
        print("overlap", bad, "discarding", len(out), flush=True)
    else:
        with open(res, "a") as f:
            for r in out: f.write(json.dumps(r) + "\n")
        for r in out:
            print(f"  {r['model']:16s} {r['variant']:7s} {r['rt']:4s} {r['status'][:50]:10s} med={r.get('median_ms', -1):.3f} relL2={r.get('rel_l2_mean', -1):.4f}", flush=True)
    subprocess.run(["ssh", "k1", f"rm -f {RD}/res/*.out"])
    print(f"hold {hold:.0f}s {len(out)} jobs", flush=True)
    time.sleep(max(20, hold / 2))
with open(res, "a") as f:
    for j in jobs:
        if j not in done():
            f.write(json.dumps(dict(model=j[0], variant=j[1], rt=j[2], board="k1", status="FAILED no result after 2 attempts")) + "\n")
print("k1 bench done", flush=True)
