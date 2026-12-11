"""Smoke test of the periodic K3 session without the sim: drives NWIN 20 ms windows through $BOARD_CMD, releasing every
wire model at its period with fixed inputs (the walker's own input files), and reports per node the completed jobs,
response times (v_end - release) and deadline misses (response > period). usage: smoke_periodic.py [NWIN=100]"""
import os, sys, statistics as S
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "harness"))
import vip_board as VB
K = os.environ["K3_DATA"]; NW = int(sys.argv[1]) if len(sys.argv) > 1 else 100
B = VB.PeriodicClient(os.environ["BOARD_CMD"])
f = lambda p, n=None: np.fromfile(os.path.join(K, p), np.float32)[:n]
vipl = f("vipl/in1.bin"); d, s_, g = vipl[:360 * 640], vipl[360 * 640:360 * 640 * 4] * 255.0, vipl[-3:]
IN = {"clip": [f("mm/clip_in_p0.bin", 3 * 352 * 352)], "da2": [f("mm/da2_in.bin")], "yolo": [f("mm/yolo_in.bin")],
      "vipl": [d, s_, g], "loco": [f("loco/win_5.bin", 1512)]}
resp = {n: [] for n in B.period}
for k in range(NW):
    t0 = k * 20.0
    jobs = [(n, int(round(t0 / P)), IN[n]) for n, P in B.period.items() if abs(t0 / P - round(t0 / P)) < 1e-9]
    for n, gi, st, vs, ve, outs in B.window(k, jobs):
        resp[n].append((ve - gi * B.period[n], st))
B.close()
for n, v in resp.items():
    r = [x for x, _ in v]
    if r:
        print(f"{n:5s} period {B.period[n]:5.0f} ms  completed {len(r):3d}  response median {S.median(r):7.1f} max {max(r):7.1f} ms  "
              f"misses {sum(x > B.period[n] for x in r)}  status!=0 {sum(1 for _, s in v if s)}")
    else:
        print(f"{n:5s} completed 0")
