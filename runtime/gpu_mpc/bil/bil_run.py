#!/usr/bin/env python3
"""vq-integ board-in-the-loop sampling MPC (step 2): the controller's MuJoCo plant (plant.py: full contact solver,
all collision geoms, joint limits) with the gmpc full-order planner, either on this host (CPU backend, ctypes; the
latency is modelled) or on the VENTUNO inside the XPU-RT walker (GPU kind, GMPC_SERVE; the latency is measured).

Loop (run_mpc.py semantics, one episode at a time): every tick apply the current plan's first control for one 20 ms
tick (4 physics steps), shift the plan one tick; every `replan` ticks plan from the tick's state, map patch (oracle
terrain.patch, 61 x 61 @ 4 cm around the base), command (harness.nav), gait clock, previous plan. A plan made at tick
t is applied from tick t + d (shifted d - 1):
  host:  d = replan if --latency else 1 (the modelled latency)
  board: d = max(that, ceil(lat_ms / 20)), lat_ms = the board's arrival -> plan-done time; the simulation is paused while
         the board plans (sim time does not advance), the delay is applied in sim time (forest_dog --board semantics).
Usage: bil_run.py --planner host|board [--sock PATH] --cells rubble:0.5,stairs:0.3 --seeds 0,1 --N 512 --H 25 --hn 5
       --nd 2 [--replan 2 --latency 1] [--params 17=0.10] --out RES.json"""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import argparse, ctypes, json, math, os, socket, struct, sys, time
import numpy as np
GM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # vq-integ2: this tree
sys.path.insert(0, f"{GM}/scripts")
import gmpc_py as G  # noqa: E402
sys.path.insert(0, G.LOCO_STUDY)
import plant as PL  # noqa: E402
import terrain as T  # noqa: E402
import harness as Hn  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--planner", default="host"); ap.add_argument("--sock", default=f"{STUDY_ROOT}/vq_integ2/sock/bil.sock")
ap.add_argument("--cells", default="rubble:0.5"); ap.add_argument("--seeds", default="0")
ap.add_argument("--N", type=int, default=512); ap.add_argument("--H", type=int, default=25); ap.add_argument("--hn", type=int, default=5)
ap.add_argument("--nd", type=int, default=2); ap.add_argument("--nd0", type=int, default=8); ap.add_argument("--nsub", type=int, default=2)
ap.add_argument("--replan", type=int, default=1); ap.add_argument("--latency", type=int, default=0)
ap.add_argument("--v", type=float, default=0.5); ap.add_argument("--gait_amp", type=float, default=0.10); ap.add_argument("--jrange", default="default")
ap.add_argument("--threads", type=int, default=16); ap.add_argument("--max_ticks", type=int, default=100000)
ap.add_argument("--out", default=None)
a = ap.parse_args()
K = a.hn + 1
# the controller's planner wrapper (loco-hybrid 047b6e1 gmpc_planner.GmpcDial: its host gmpc CPU build with GP_COSTV1)
# for host planning, plan shifting and the action map; the board planner replaces only the plan call
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from dial_go1 import DialCfg  # noqa: E402
from gmpc_planner import GmpcDial  # noqa: E402
cfg = DialCfg(Nsample=a.N, Hsample=a.H, Hnode=a.hn, Ndiffuse=a.nd, substeps=a.nsub, gait_amp=a.gait_amp, jrange=a.jrange)
GD = GmpcDial(cfg, threads=a.threads)
host_plan = GD.plan_fn(1)
n, res = cfg.map_n, cfg.map_res


class Board:
    def __init__(self, path):
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); self.s.connect(path); self.seq = 0

    def _rd(self, k):
        b = b""
        while len(b) < k:
            c = self.s.recv(k - len(b))
            if not c: raise RuntimeError("board closed the link")
            b += c
        return b

    def plan(self, st, patch, cmd, seed, nd, nodes):
        self.seq += 1
        hdr = struct.pack("<IIiiIi", 0x434D5047, self.seq, K, nd, seed, n)
        t0 = time.perf_counter()
        self.s.sendall(hdr + st.astype("<f4").tobytes() + np.asarray(cmd, "<f4").tobytes() + nodes.astype("<f4").tobytes() + patch.astype("<f4").tobytes())
        h = struct.unpack("<II", self._rd(8)); assert h == (0x52504D47, self.seq), h
        nodes_n = np.frombuffer(self._rd(K * 48), "<f4").reshape(K, 12).copy(); u0 = np.frombuffer(self._rd(48), "<f4").copy()
        tm = np.frombuffer(self._rd(48), "<f8")
        return nodes_n, u0, dict(lat_ms=float(tm[0]), exec_ms=float(tm[1]), wait_ms=float(tm[2]), dev_ms=float(tm[3]), rtt_ms=(time.perf_counter() - t0) * 1e3,
                                  t_arr_ns=int(tm[4]), t_done_ns=int(tm[5]), seq=self.seq)

    def close(self):
        try: self.s.sendall(struct.pack("<II", 0x45534F4C, 0))
        except OSError: pass
        self.s.close()


B = Board(a.sock) if a.planner == "board" else None
cells = [(k.split(":")[0], float(k.split(":")[1])) for k in a.cells.split(",")]
seeds = [int(s) for s in a.seeds.split(",")]
eps_out, lat_all = [], []
for cell in cells:
    for seed in seeds:
        e = Hn.Episode([cell], seed=seed, v_cmd=a.v)
        GD.calls = 0; GD.seed = seed
        Y = np.tile(GD.q2act(PL.DEFAULT_Q), (K, 1)).astype(np.float32)
        pending = None; tick = 0; lats = []; first = True; delays = []
        while not e.done and tick < a.max_ticks:
            if pending is not None and tick == pending[0]:
                Y = GD.shift(pending[1], pending[2]) if pending[2] > 0 else pending[1]; pending = None
            e.p.step_targets(GD.act2q(Y[0]).astype(np.float64)); e.check()
            Y = GD.shift(Y)
            if tick % a.replan == 0 and not e.done:
                b = e.p.base(); x, y = float(b["pos"][0]), float(b["pos"][1])
                patch = T.patch(e.c, x, y, n, res).astype(np.float32)
                c0 = [x, y, float(T.height_at(e.c, x, y)) - 0.6]
                v, wz, psi = Hn.nav(b, e.v)
                nd = a.nd0 if first else a.nd
                dmod = a.replan if (a.latency and a.replan > 1 and not first) else 1
                if B is None:
                    t0 = time.perf_counter()
                    yn, _, _ = host_plan(patch[None], np.array([c0], np.float32), e.p.d.qpos[None], e.p.d.qvel[None], Y[None], None,
                                         np.array([e.p.t], np.float32), np.array([[v, wz, psi]], np.float32), nd)
                    yn = np.asarray(yn[0], np.float32); d = dmod; lats.append((time.perf_counter() - t0) * 1e3)
                else:
                    GD.calls += 1
                    st = np.concatenate([e.p.d.qpos, e.p.d.qvel]).astype(np.float32)
                    yn, _, tm = B.plan(st, patch, [c0[0], c0[1], v, wz, psi, e.p.t], (seed * 1000003 + GD.calls) & 0xFFFFFFFF, nd, Y.copy())
                    d = dmod if first else max(dmod, int(math.ceil(tm["lat_ms"] / 20.0))); tm.update(tick=tick, nd=nd, d=d); lats.append(tm)
                first = False
                delays.append(d)
                if d == 1: Y = yn
                else: pending = (tick + d, yn, d - 1)
            tick += 1
        r = e.result(); u, c = np.unique(delays, return_counts=True); r.update(cell=list(cell), seed=seed, delays={str(int(k)): int(v) for k, v in zip(u, c)})
        if B is None:
            r["plan_ms_host_median"] = float(np.median(lats)) if lats else None
        else:
            L = np.array([t["lat_ms"] for t in lats]); X = np.array([t["exec_ms"] for t in lats]); R = np.array([t["rtt_ms"] for t in lats])
            r["board_lat_ms"] = dict(median=float(np.median(L)), p90=float(np.percentile(L, 90)), p99=float(np.percentile(L, 99)), max=float(L.max()), n=len(L))
            r["board_exec_ms_median"] = float(np.median(X)); r["rtt_ms_median"] = float(np.median(R))
            lat_all += list(L)
            r["plans"] = lats       # vq-integ2: per-plan board timing (arrival / done on the board clock, the walker trace's clock)
        print(json.dumps({k: r[k] for k in ("cell", "seed", "success", "fell", "x", "speed", "delays")} | ({"lat": r.get("board_lat_ms")} if B else {})), flush=True)
        eps_out.append(r)
if B is not None: B.close()
out = dict(args=vars(a), episodes=eps_out, lat_ms_all=lat_all)
if a.out: json.dump(out, open(a.out, "w"), indent=1)
