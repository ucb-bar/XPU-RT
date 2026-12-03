"""map_ab.py FRAMES.bin PORT_A PORT_B [--json OUT]: recorded depth frames (runtime/emap/scripts/record.py 'EMF1') sent
through the map_server.py protocol (update, then a 61 x 61 0.04 m patch at the base) to two map servers, e.g.
--backend mini (MiniMap, torch) and --backend k3 (emap_serve on the host or the K3). Per frame: valid-mask agreement
and max-abs height difference over cells valid in both; update ms and board ms."""
import argparse, json, struct
from multiprocessing.connection import Client
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("frames"); ap.add_argument("pa", type=int); ap.add_argument("pb", type=int)
ap.add_argument("--json", default=None); a = ap.parse_args()
b = open(a.frames, "rb").read(); assert b[:4] == b"EMF1"
W, H, nf = struct.unpack("<3i", b[4:16]); fovy = struct.unpack("<f", b[16:20])[0]; p = 20
A, B = Client(("127.0.0.1", a.pa), authkey=b"loco-hybrid"), Client(("127.0.0.1", a.pb), authkey=b"loco-hybrid")
for C in (A, B): C.send([dict(op="reset", env=0)]); C.recv()
rows = []
for k in range(nf):
    f = np.frombuffer(b[p:p + 64], np.float32); p += 64
    d = np.frombuffer(b[p:p + 4 * W * H], np.float32).reshape(H, W); p += 4 * W * H
    base, t, R, fb = f[:3], f[3:6], f[6:15].reshape(3, 3), float(f[15])
    ops = [dict(op="update", env=0, depth=d, fovy=fovy, R=R, t=t, base=base),
           dict(op="patch", env=0, cx=float(base[0]), cy=float(base[1]), n=61, res=0.04, fallback=fb)]
    A.send(ops); ra = A.recv(); B.send(ops); rb = B.recv()
    (ha, oka, _), (hb, okb, _) = ra[1], rb[1]
    both = oka & okb
    rows.append(dict(k=k, ok_agree=float((oka == okb).mean()), ok_a=float(oka.mean()), h_maxabs=float(np.abs(ha - hb)[both].max()) if both.any() else 0.0,
                     filled_maxabs=float(np.abs(ha - hb).max()), a_ms=ra[0]["ms"], b_ms=rb[0]["ms"], b_board_ms=rb[0].get("board_ms")))
s = dict(frames=nf, W=W, H=H, ok_agree_min=min(r["ok_agree"] for r in rows), h_maxabs=max(r["h_maxabs"] for r in rows),
         filled_maxabs=max(r["filled_maxabs"] for r in rows), a_ms_med=float(np.median([r["a_ms"] for r in rows])),
         b_ms_med=float(np.median([r["b_ms"] for r in rows])),
         b_board_ms_med=float(np.median([r["b_board_ms"] for r in rows])) if rows[0]["b_board_ms"] is not None else None)
print("SUMMARY", json.dumps(s))
if a.json: json.dump(dict(summary=s, rows=rows), open(a.json, "w"), indent=1)
A.send("close"); B.send("close")
