#!/usr/bin/env python3
"""A17 on the K1: COCO val2017 (first 500) raw head outputs of a vendor yolov8 build on the K1 (a7bench_c, vendor ORT /
SpaceMIT EP default), in chunks of 100 images (K1 disk), outputs cast to float16 on the board and fetched as md5-checked
1 MB parts (the K1 sshd drops large transfers); every board session under flock .k1_board after the K1 idle check.
  k1_coco.py <model> <variant> <rt> <S>   -> a17/coco_k1/raw_<model>_<variant>.<rt>.k1.npz (y float32 [500, n])"""
import hashlib, os, subprocess, sys, time
import numpy as np
m, v, rt, S = sys.argv[1:5]
RD = "/root/dima_vsros_a7_k1"; L = "/scratch2/dima/vsros_sweep/a7_riscv/a17/coco_k1"; os.makedirs(L, exist_ok=True)
LOCK = ["flock", "/scratch2/dima/vsros_sweep/.k1_board"]; SSH = ["ssh", "-o", "BatchMode=yes", "k1"]
X = np.load(f"/scratch2/dima/vsros_sweep/a11_yolo/out/x{S}.npz")["x"].astype(np.float32)
def sh(c, **k): return subprocess.run(c, capture_output=True, text=True, **k)
Y = []
for c0 in range(0, len(X), 100):
    tag = f"{m}.{v}.{rt}.c{c0}"
    part = f"{L}/{tag}.f16"
    if not os.path.exists(part):
        X[c0:c0 + 100].tofile(f"/tmp/claude-1172/{tag}.in")
        cmd = (f"/scratch2/dima/vsros_sweep/k1/scripts/idle_check.sh | head -1; "
               f"cat /tmp/claude-1172/{tag}.in | ssh -o BatchMode=yes k1 'cat > {RD}/a17in/{tag}.in'; "
               f"ssh -o BatchMode=yes k1 'cd {RD}/onnx && timeout 280 ../board/a7bench_c {m}.{v}.onnx {rt} k1 ../a17in/{tag}.in 100 {m}.calib.bin ../res/{tag}.out | tail -1; "
               f"rm -f ../a17in/{tag}.in; cd ../res && python3 -c \"import numpy as np; np.fromfile(\\\"{tag}.out\\\", np.float32).astype(np.float16).tofile(\\\"{tag}.f16\\\")\" && rm -f {tag}.out && "
               f"split -b 256K {tag}.f16 {tag}.p. && md5sum {tag}.p.* > {tag}.md5 && md5sum {tag}.f16'")
        r = sh(LOCK + ["bash", "-c", cmd]); os.remove(f"/tmp/claude-1172/{tag}.in")
        print(tag, r.stdout.strip().replace("\n", " | ")[-200:], flush=True)
        if "status=ok" not in r.stdout: sys.exit(f"{tag} failed: {r.stdout} {r.stderr}")
        full = r.stdout.strip().split("\n")[-1].split()[0]
        for t in range(6):
            if sh(LOCK + ["scp", "-q", f"k1:{RD}/res/{tag}.md5", f"{L}/{tag}.md5"]).returncode == 0: break
            time.sleep(3)
        parts = [l.split() for l in open(f"{L}/{tag}.md5")]
        for i in range(0, len(parts), 10):
            batch = parts[i:i + 10]
            for t in range(6):
                need = [p for mm, p in batch if not (os.path.exists(f"{L}/{p}") and hashlib.md5(open(f"{L}/{p}", "rb").read()).hexdigest() == mm)]
                if not need: break
                sh(LOCK + ["bash", "-c", "; ".join(f"timeout 60 scp -q k1:{RD}/res/{p} {L}/{p}" for p in need)])
                time.sleep(1)
        data = b"".join(open(f"{L}/{p}", "rb").read() for mm, p in parts)
        if hashlib.md5(data).hexdigest() != full: sys.exit(f"{tag} md5 mismatch")
        open(part, "wb").write(data); [os.remove(f"{L}/{p}") for mm, p in parts]
        sh(LOCK + SSH + [f"rm -f {RD}/res/{tag}.*"])
    Y.append(np.fromfile(part, np.float16).astype(np.float32).reshape(-1 if False else min(100, len(X) - c0), -1))
np.savez(f"{L}/raw_{m}_{v}.{rt}.k1.npz", y=np.concatenate(Y), mode="k1 board", args=f"{m}.{v}.{rt}")
for c0 in range(0, len(X), 100): os.remove(f"{L}/{m}.{v}.{rt}.c{c0}.f16")
print("done", m, v, rt, flush=True)
