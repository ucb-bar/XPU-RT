#!/usr/bin/env python3
"""A17 on the K1: vendor builds over A17 input subsets with a7bench_c (outputs written on the board), then the outputs
fetched as md5-checked 1 MB chunks (the K1 sshd drops large transfers). Every board session under flock .k1_board, with
the K1 agent's idle check before each hold.
  k1_a17.py jobs.txt     jobs: "<name> <model>.<variant> <cpu|ep> <in.bin (in a17in)> <n>" -> a17/k1out/<name>.out"""
import hashlib, os, subprocess, sys, time
RD = "/root/dima_vsros_a7_k1"; L = "/scratch2/dima/vsros_sweep/a7_riscv/a17/k1out"; os.makedirs(L, exist_ok=True)
LOCK = ["flock", "/scratch2/dima/vsros_sweep/.k1_board"]; SSH = ["ssh", "-o", "BatchMode=yes", "k1"]
jobs = [l.split() for l in open(sys.argv[1]) if l.strip()]
def sh(cmd, **k): return subprocess.run(cmd, capture_output=True, text=True, **k)
for name, mv, rt, inb, n in jobs:
    if os.path.exists(f"{L}/{name}.out"): continue
    base = mv.split(".")[0]
    idle = sh(LOCK + ["bash", "-c", "/scratch2/dima/vsros_sweep/k1/scripts/idle_check.sh | head -1; " + " ".join(SSH) +
                      f" 'cd {RD}/onnx && timeout 250 ../board/a7bench_c {mv}.onnx {rt} k1 ../a17in/{inb} {n} {base}.calib.bin ../res/{name}.out | tail -1;"
                      f" cd ../res && rm -f {name}.p.* && split -b 256K {name}.out {name}.p. && md5sum {name}.p.* > {name}.md5 && md5sum {name}.out'"])
    print(name, idle.stdout.strip().replace("\n", " | ")[-260:], flush=True)
    if "status=ok" not in idle.stdout:
        open(f"{L}/{name}.FAILED", "w").write(idle.stdout + idle.stderr); continue
    full_md5 = idle.stdout.strip().split("\n")[-1].split()[0]
    md5s = None
    for t in range(6):
        r = sh(LOCK + ["scp", "-q", f"k1:{RD}/res/{name}.md5", f"{L}/{name}.md5"])
        if r.returncode == 0: md5s = [l.split() for l in open(f"{L}/{name}.md5")]; break
        time.sleep(3)
    if md5s is None:
        print(name, 'md5 list fetch failed', flush=True); continue
    parts = []
    for m, p in md5s:
        for t in range(8):
            sh(LOCK + ["timeout", "60", "scp", "-q", f"k1:{RD}/res/{p}", f"{L}/{p}"])
            if os.path.exists(f"{L}/{p}") and hashlib.md5(open(f"{L}/{p}", "rb").read()).hexdigest() == m: break
            time.sleep(2)
        parts.append(f"{L}/{p}")
    data = b"".join(open(p, "rb").read() for p in parts)
    if hashlib.md5(data).hexdigest() == full_md5:
        open(f"{L}/{name}.out", "wb").write(data); [os.remove(p) for p in parts]
    else: print(name, "md5 mismatch", flush=True)
    sh(LOCK + SSH + [f"rm -f {RD}/res/{name}.p.* {RD}/res/{name}.out {RD}/res/{name}.md5"])
    time.sleep(5)
print("k1 a17 done", flush=True)
