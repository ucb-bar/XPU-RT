"""plan_ab.py PORT_A PORT_B [--n 20] [--cfg N256_H25_D4_w] [--terrain flat|rough] [--json OUT]: the same chain of plan
requests (the isaac_hybrid.py protocol: warm start from the previous reply, shifted one node, as the runner does) sent to
two plan servers, e.g. gmpc_server.py (host library) and gmpc_k3_server.py (gmpc_serve, host build or the K3). B is
fed A's previous reply (the per-plan difference, not compounded), or with --chain its own. Both servers must be fresh
(GmpcDial seeds each plan with its call count) and see one plan per step. Prints per-plan node max-abs (nodes 1..: node
0 is fixed), plan_ms / board_ms, and a summary."""
import argparse, json, sys
from multiprocessing.connection import Client
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("pa", type=int); ap.add_argument("pb", type=int)
ap.add_argument("--n", type=int, default=20); ap.add_argument("--terrain", default="flat"); ap.add_argument("--json", default=None); ap.add_argument("--chain", action="store_true")
ap.add_argument("--N", type=int, default=256); ap.add_argument("--H", type=int, default=25); ap.add_argument("--D", type=int, default=4)
a = ap.parse_args()
cfg = dict(Nsample=a.N, Hsample=a.H, Hnode=5, Ndiffuse=a.D, gait_amp=0.10, jrange="wide")
HOME = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5])
rng = np.random.default_rng(3)
patch = np.zeros((61, 61), np.float32)
if a.terrain == "rough":
    g = rng.uniform(0, 0.06, (31, 31)); patch = np.kron(g, np.ones((2, 2)))[:61, :61].astype(np.float32); patch[25:36, 30:] += 0.08
A, B = Client(("127.0.0.1", a.pa), authkey=b"loco-hybrid"), Client(("127.0.0.1", a.pb), authkey=b"loco-hybrid")
def req(qp, qv, t, Y, cold):
    return dict(cfg=cfg, qpos=qp[None], qvel=qv[None], patch=patch[None], c0=np.array([[0.0, 0.0, -0.6]], np.float32),
                t=np.array([t], np.float32), cmd=np.array([[0.5, 0.0, 0.0]], np.float32), Y=None if Y is None else Y[None].astype(np.float32), cold=cold)
def shift(C, Y): C.send(dict(op="shift", cfg=cfg, Y=Y, k=1)); return C.recv()["Y"]
rows = []; Ya = Yb = None
for k in range(a.n):
    qp = np.concatenate([[0.02 * k, 0, 0.30], [1, 0, 0, 0], HOME + 0.02 * np.sin(k + np.arange(12))]).astype(np.float32)
    qv = np.concatenate([[0.4, 0, 0], np.zeros(3), 0.3 * np.cos(k + np.arange(12))]).astype(np.float32)
    t = 0.02 * k
    A.send(req(qp, qv, t, Ya, Ya is None)); ra = A.recv()
    B.send(req(qp, qv, t, Yb if a.chain else Ya, (Yb if a.chain else Ya) is None)); rb = B.recv()
    d = np.abs(rb["Y"] - ra["Y"])[0, 1:]
    row = dict(k=k, max=float(d.max()), med=float(np.median(d)), a_ms=ra["plan_ms"], b_ms=rb["plan_ms"], b_board_ms=rb.get("board_ms"))
    sa, sb = shift(A, ra["Y"][0]), shift(B, rb["Y"][0])
    row["shift_same"] = float(np.abs(shift(B, ra["Y"][0]) - sa).max())
    rows.append(row); print(json.dumps(row), flush=True)
    Ya, Yb = sa, sb
med = lambda key: float(np.median([r[key] for r in rows if r[key] is not None])) if any(r[key] is not None for r in rows) else None
summ = dict(cfg=cfg, terrain=a.terrain, n=a.n, chain=a.chain, max=max(r["max"] for r in rows), med=med("med"), shift_max=max(r["shift_same"] for r in rows), a_ms_med=med("a_ms"), b_ms_med=med("b_ms"), b_board_ms_med=med("b_board_ms"))
print("SUMMARY", json.dumps(summ))
if a.json: json.dump(dict(summary=summ, rows=rows), open(a.json, "w"), indent=1)
A.send("close"); B.send("close")
