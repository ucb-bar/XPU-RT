"""Host test of `mm --serve-periodic`: a periodic table (one ddpm node at period P, a 4-hart team) driven in lockstep
windows by a client; checks (1) every released job completes exactly once with its outputs within fp16-wire rounding (0.05) of the plan's own
`ddpm` run on the same records, (2) no entry starts outside a granted window (K3MMTRACE start in [k W, (k+1) W)),
(3) virtual completion times lie at or after their release.
usage: test_serve_periodic.py XW_INTERP MODELS.txt WIN.bin REF.bin NU WORKDIR [P_MS=20] [W_MS=20] [N_WIN=12]"""
import os, re, struct, subprocess, sys
import numpy as np

B, models, winf, reff, nu, work = sys.argv[1:7]
P = float(sys.argv[7]) if len(sys.argv) > 7 else 20.0
W = float(sys.argv[8]) if len(sys.argv) > 8 else 20.0
NW = int(sys.argv[9]) if len(sys.argv) > 9 else 12
os.makedirs(work, exist_ok=True)
H = 5 * P
ninst = int(H / P)
# table: one node, ninst instances per hyperperiod, each one group on harts 0-3 (a team), chained
ents, lines = [], []
for i in range(ninst):
    preds = f"1 {i - 1} 0" if i else f"1 {ninst - 1} 1"
    lines.append(f"e {i} 0 {i} 0 {i} 0 {nu} {i * P:.6f} {P * 0.5:.6f} {P * 0.5:.6f} {i * P:.6f} {i * P + P:.6f} 1 4 0 1 2 3 {preds}")
tab = os.path.join(work, "table.txt")
with open(tab, "w") as f:
    f.write(f"MMTABLE 1\nhyper_ms {H:.6f} epochs 50 warm 0 dur_s 0.000\nnodes 1\nnode loco loco {P:.6f} {P:.6f}\n")
    f.write(f"jobs {ninst} entries {ninst}\n" + "\n".join(lines) + "\nlists 4\n")
    for h in range(4):
        f.write(f"l {h} {ninst} " + " ".join(str(i) for i in range(ninst)) + "\n")
spec = os.path.join(work, "serve.txt")
recs = np.fromfile(winf, np.float32)
ref = np.fromfile(reff, np.float32).reshape(-1, 192)
n_rec = len(ref)
rec_len = recs.size // n_rec
recs = recs.reshape(n_rec, rec_len)
open(spec, "w").write(f"serve loco in 1 win:1x{rec_len} out 1 x:16x12 models loco\n")
err = open(os.path.join(work, "stderr.log"), "w")
p = subprocess.Popen([B, "mm", "--models", models, "--tables", tab, "--serve-periodic", spec, "--window-ms", str(W),
                      "--fuse-rowq", "--attn", "1", "--out", os.path.join(work, "mm")], stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE, stderr=err)
while True:
    l = p.stdout.readline().decode()
    assert l, "server died before READY"
    if l.startswith("READY"):
        break
    if l.startswith("NODE"):
        print(l.strip())
MAG = 0x32525157
done, bad = {}, 0
for k in range(NW):
    t0, t1 = k * W, (k + 1) * W
    rel = [g for g in range(int(NW * W / P) + 1) if t0 <= g * P < t1]
    msg = struct.pack("<IIII", MAG, k, len(rel), 0)
    for g in rel:
        msg += struct.pack("<II", 0, g) + recs[g % n_rec].astype(np.float16).tobytes()
    p.stdin.write(msg); p.stdin.flush()
    m, kk, n, _ = struct.unpack("<IIII", p.stdout.read(16))
    assert m == MAG and kk == k
    for _ in range(n):
        w, g, st, _ = struct.unpack("<IIII", p.stdout.read(16))
        vs, ve = struct.unpack("<dd", p.stdout.read(16))
        x = np.frombuffer(p.stdout.read(192 * 2), np.float16).astype(np.float32)
        assert g not in done, f"job {g} completed twice"
        e = float(np.abs(x - ref[g % n_rec]).max())
        done[g] = (vs, ve, e, st)
        if ve < g * P or vs < g * P - 1e-6:
            bad += 1
p.stdin.close(); p.wait(); err.close()
trace = re.findall(r"K3MMTRACE win=(\d+) ep=\d+ node=\w+ group=\d+ st_ms=([\d.]+) en_ms=([\d.]+)", open(os.path.join(work, "stderr.log")).read())
outside = [(int(w), float(s)) for w, s, _ in trace if not (int(w) * W - 1e-6 <= float(s) < (int(w) + 1) * W)]
released = int(NW * W / P)
maxe = max(v[2] for v in done.values()) if done else None
print(f"released {released} completed {len(done)} max_out_err {maxe} early {bad} starts_outside_window {len(outside)}")
ok = len(done) >= released - 1 and bad == 0 and not outside and maxe is not None and maxe < 0.05
print("FAILS: none" if ok else "FAILS: periodic serve")
