"""Isaac-free replica of the legged harness's kinematic reference arm (kin_pgt) on forest_ground_v2.

Same as the harness (diffloco_steer g2cl.py kin arm; fgcl.py --env forest_ground_v2): seeded spawn (rng [seed, rep,
163]), planner P* (planner.py, verbatim) with the GT centreline and the v2 body raster, persons = GT people inside
the 60.4 deg / 20 m camera FOV (avoid.oracle_points per env) through avoid.Tracks + the harness's pstar_persons
memory, control_vec (ectl vec), unicycle at <= V, trunk 0.30 m above the terrain, sim dt 5 ms, plan 10 Hz, control and
people 50 Hz, obstacle / soft test 50 Hz (outcome.TrunkTest), person < 0.5 m, off-trail > 5 m, success progress >=
L - 1, cap 2 L / V. Physics is absent (the harness's kin arm writes the pose every 20 ms and zero velocity).

python -m fg2.kinsim --trail_seed 31000 --speed 0.5 --people 1 --reps 2 --out runs/kin.jsonl
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import avoid as AV                                        # forest2 avoid.py, verbatim
from planner import Path, Planner                         # forest2 swnav/planner.py, verbatim

from .common import VERSION, fpr_path
from .layout_v2 import make_layout_v2, split_of
from . import raster_v2 as RV
from . import people_v2 as PV
from .outcome import TrunkTest

# Pgt planner kwargs: "steer" = diffloco_steer's frozen Stage 3 arms (vmax_lat 0: control_vec then has no lateral
# correction); "lat" = the same with vmax_lat 0.3 (P*'s lateral law k_lat (o - l) realised as a heading offset)
PKWS = {"steer": {"w_p": 1.0, "v_near": 1.5, "near_lat": 2.0, "a_lat": 4.0, "lat_v": 0.3, "vmax_lat": 0.0, "T": 6.0},
        "lat": {"w_p": 1.0, "v_near": 1.5, "near_lat": 2.0, "a_lat": 4.0, "lat_v": 0.3, "vmax_lat": 0.3, "T": 6.0}}
HFOV = 2 * math.atan(20.955 / 36.0)
Z_TRUNK = 0.30


def oracle_points_env(p_xy, yaw, people_xy, hfov=HFOV, rmax=20.0):
    """avoid.oracle_points with per-env people (n, P, 2)."""
    n, P = p_xy.shape[0], people_xy.shape[1]
    d = people_xy - p_xy[:, None]
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    xb = c * d[..., 0] + s * d[..., 1]; yb = -s * d[..., 0] + c * d[..., 1]
    vis = (xb > 0.3) & (xb < rmax) & (torch.atan2(yb.abs(), xb) < hfov / 2)
    pts = torch.zeros(n, AV.K, 2); ok = torch.zeros(n, AV.K, dtype=torch.bool)
    m = min(P, AV.K)
    pts[:, :m] = people_xy[:, :m]; ok[:, :m] = vis[:, :m]
    return pts, ok


def control_vec(P_, pose, path, o, v, kpsi=4.0):
    """verbatim from the harness"""
    x, y, yaw = pose
    s0, l0, _h = path.frame(x, y)
    a_ = path.point(np.array(s0 + 0.5), np.array(0.0)); b_ = path.point(np.array(s0 + P_.Ld), np.array(0.0))
    hb = math.atan2(float(b_[1] - a_[1]), float(b_[0] - a_[0]))
    vl = max(-P_.vmax_lat, min(P_.vmax_lat, P_.k_lat * (o - l0)))
    e = (hb + math.atan2(vl, max(v, 0.15)) - yaw + math.pi) % (2 * math.pi) - math.pi
    om = max(-3.0, min(3.0, kpsi * e))
    sp = min(P_.V, math.hypot(v, vl)) * max(0.0, math.cos(e))
    return sp, 0.0, om


def make_pstar_persons(N, HF):
    pmem = [dict() for _ in range(N)]

    def pstar_persons(i, t, pxy, yaw_i, tr):
        """verbatim from the harness"""
        c, s = math.cos(yaw_i), math.sin(yaw_i)
        cur = []
        P_ = tr.pts[i].cpu().numpy(); O_ = tr.ok[i].cpu().numpy(); Vv = tr.vel[i].cpu().numpy(); tc = float(tr.tcap[i])
        dtp = min(max(t - tc, 0.0), 1.5)
        for j in range(P_.shape[0]):
            if O_[j]:
                cur.append((P_[j, 0] + Vv[j, 0] * dtp, P_[j, 1] + Vv[j, 1] * dtp, Vv[j, 0], Vv[j, 1]))
        keep = {}
        for kk, (mx, my, vx, vy, ts) in pmem[i].items():
            a = min(t - ts, 1.5)
            qx, qy = mx + vx * a, my + vy * a
            dx, dy = qx - pxy[0], qy - pxy[1]
            xb = c * dx + s * dy; yb = -s * dx + c * dy
            infov = xb > 0.3 and abs(math.atan2(yb, xb)) < HF
            if t - ts > 3.0 or xb < -1.5 or infov:
                continue
            if any((qx - q[0]) ** 2 + (qy - q[1]) ** 2 < 0.49 for q in cur):
                continue
            keep[kk] = (mx, my, vx, vy, ts)
        for j, q in enumerate(cur):
            keep[("c", round(t, 2), j)] = (q[0], q[1], q[2], q[3], t)
        if len(keep) > 16:
            keep = dict(sorted(keep.items(), key=lambda kv: -kv[1][4])[:16])
        pmem[i] = keep
        out = list(cur)
        for kk, (mx, my, vx, vy, ts) in keep.items():
            if kk[0] == "c" and ts == t:
                continue
            a = min(t - ts, 1.5)
            out.append((mx + vx * a, my + vy * a, vx, vy))
        return out
    return pstar_persons


def run(seed, V, people_on, reps, rep0=0, split=None, dt=0.005, cap=None, log_hz=5.0, nav="lat"):
    fpr_path()
    from fpr.layout import LayoutGeom
    split = split or split_of(seed)
    lay = make_layout_v2(seed, split)
    geom = LayoutGeom(lay)
    poly = [(float(x), float(y)) for x, y in geom.tr.xy]
    total = float(geom.tr.s[-1])
    cap = cap or 2.0 * total / V
    N = reps; rep_of = [rep0 + r for r in range(N)]
    Wt = torch.tensor(poly, dtype=torch.float64)
    seg = Wt[1:] - Wt[:-1]; seglen = seg.norm(dim=1); cum = torch.cat([torch.zeros(1, dtype=torch.float64), seglen.cumsum(0)])

    def progress(pxy):
        d = pxy[:, None, :] - Wt[None, :-1, :]
        tp = ((d * seg[None]).sum(-1) / seglen[None] ** 2).clamp(0, 1)
        proj = Wt[None, :-1, :] + tp[..., None] * seg[None]
        dist = (pxy[:, None, :] - proj).norm(dim=-1); k = dist.argmin(1); ar = torch.arange(len(pxy))
        return cum[k] + tp[ar, k] * seglen[k], dist[ar, k]

    field = RV.Field(RV.raster(lay, "body"))
    pfield = RV.Field(RV.raster(lay, "person"))
    TT = TrunkTest(lay)
    ppl = PV.place_people_v2(poly[::4], 1000 + seed, V, pfield) if people_on else []
    PS = PV.PeopleSim(ppl, N, pfield) if ppl else None
    gt_path = Path(np.asarray(poly))
    planners = [Planner(V=V, **PKWS[nav]) for _ in range(N)]
    trk_gt = AV.Tracks(N, "cpu")
    pstar_persons = make_pstar_persons(N, HFOV / 2 - math.radians(2.2))
    # spawn (C163 draws, as the harness)
    off = np.zeros((N, 4))
    for i in range(N):
        g = np.random.default_rng([int(seed), int(rep_of[i]), 163])
        off[i] = [g.uniform(0.4, 0.6), g.uniform(-0.05, 0.05), g.uniform(0.95, 1.05), g.uniform(-math.pi / 180, math.pi / 180)]
    y0 = math.atan2(poly[8][1] - poly[0][1], poly[8][0] - poly[0][0])
    kin = np.stack([off[:, 0], off[:, 1], off[:, 3] + y0], 1)          # x, y, yaw
    plan_every, ctl_every, yolo_every, test_every = 20, 4, 20, 4
    traj_every = max(1, int(round(1.0 / log_hz / dt)))
    ps_cmd = np.zeros((N, 3)); ps_cmd[:, 0] = V
    ps_plan = [(0.0, V)] * N
    done = np.zeros(N, bool); outcome = ["timeout"] * N; t_end = [float("nan")] * N; hit_kind = [None] * N
    maxprog = np.zeros(N); min_pd = np.full(N, 1e9); soft = np.zeros(N); live_t = np.zeros(N)
    trajs = [[] for _ in range(N)]; plan_log = [[] for _ in range(N)]; hold_t = np.zeros(N)
    S = int(math.ceil(cap / dt)) + 2
    t0w = time.time()
    k = 0
    # the kinematic pose and the v2 people change only at control ticks (every ctl_every steps) and every check of the
    # harness that can change its result between ticks is evaluated on ticks too (plan / persons every 20 steps, trunk
    # test every 4): stepping tick to tick gives the harness's outcomes; live time is accumulated per tick
    for k in range(0, S - 1, ctl_every):
        t = k * dt
        pxy = kin[:, :2].copy(); yaw = kin[:, 2].copy()
        if PS is not None and k % yolo_every == 0:
            gpts, gok = oracle_points_env(torch.tensor(pxy, dtype=torch.float32), torch.tensor(yaw, dtype=torch.float32),
                                          torch.tensor(PS.xy(), dtype=torch.float32), hfov=HFOV)
            allm = torch.ones(N, dtype=torch.bool)
            trk_gt.capture(allm, gpts, gok, t, origin=torch.tensor(pxy, dtype=torch.float32)); trk_gt.publish(allm)
        if k % plan_every == 0 or k % ctl_every == 0:
            for i in range(N):
                if done[i]:
                    continue
                pose = (float(pxy[i, 0]), float(pxy[i, 1]), float(yaw[i]))
                if k % plan_every == 0:
                    pl = pstar_persons(i, t, pxy[i], float(yaw[i]), trk_gt) if PS is not None else []
                    ps_plan[i] = planners[i].plan(t, pose, gt_path, field, pl)
                    if len(plan_log[i]) < 4000:
                        plan_log[i].append((round(t, 2), round(ps_plan[i][0], 2), round(ps_plan[i][1], 2), len(pl)))
                o_, v_ = ps_plan[i]
                ps_cmd[i] = control_vec(planners[i], pose, gt_path, o_, v_)
        if k % ctl_every == 0:
            dtc = ctl_every * dt
            sp = np.minimum(ps_cmd[:, 0], V); om = np.clip(ps_cmd[:, 2], -1.5, 1.5); vl = np.clip(ps_cmd[:, 1], -V, V)
            ky = kin[:, 2].copy()
            m = ~done
            kin[m, 2] = ky[m] + om[m] * dtc
            kin[m, 0] += (sp[m] * np.cos(ky[m]) - vl[m] * np.sin(ky[m])) * dtc
            kin[m, 1] += (sp[m] * np.sin(ky[m]) + vl[m] * np.cos(ky[m])) * dtc
            hold_t += (sp < 0.05) & m
            if PS is not None:
                PS.step(t, dtc, pxy, yaw, live=~done)
        # ---- after the physics step
        pxy = kin[:, :2]; yaw = kin[:, 2]
        s_, lat_ = progress(torch.tensor(pxy))
        s_ = s_.numpy(); lat_ = lat_.numpy()
        live = ~done
        maxprog = np.where(live, np.maximum(maxprog, s_), maxprog)
        live_t += live * dt * ctl_every
        hit = np.zeros(N, bool); pidx = np.zeros(N, int)
        if PS is not None:
            pd = np.linalg.norm(PS.xy() - pxy[:, None], axis=-1)
            pidx = pd.argmin(1); pdm = pd.min(1)
            min_pd = np.where(live, np.minimum(min_pd, pdm), min_pd)
            hit = live & (pdm < 0.5)
        tree = np.zeros(N, bool); tobj = [-1] * N
        if k % test_every == 0:
            gz = geom.height(pxy[:, 0], pxy[:, 1])
            for i in np.nonzero(live)[0]:
                c, s = math.cos(yaw[i]), math.sin(yaw[i])
                R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                hi, sc = TT.test((pxy[i, 0], pxy[i, 1], gz[i] + Z_TRUNK), R)
                soft[i] += sc
                if hi >= 0:
                    tree[i] = True; tobj[i] = hi
        if k % traj_every == 0:
            for i in np.nonzero(live)[0]:
                trajs[i].append((round(t, 2), round(float(pxy[i, 0]), 2), round(float(pxy[i, 1]), 2), round(float(lat_[i]), 2),
                                 round(float(s_[i]), 1), round(float(ps_cmd[i, 0]), 2), round(float(yaw[i]), 3)))
        offt = live & (lat_ > 5.0)
        succ = live & (s_ >= total - 1.0) & ~hit & ~tree
        term = live & (hit | tree | offt) & ~succ
        for i in np.nonzero(succ | term)[0]:
            if succ[i]:
                outcome[i] = "success"
            elif hit[i]:
                outcome[i] = "person"; hit_kind[i] = ppl[int(pidx[i])].role
            elif tree[i]:
                kd, aid = TT.kind_id(tobj[i]); outcome[i] = "obstacle"; hit_kind[i] = f"{kd}:{aid}:{tobj[i]}"
            else:
                outcome[i] = "off_trail"
            t_end[i] = (k + 1) * dt
        done |= succ | term
        if done.all():
            break
    wall = time.time() - t0w
    recs = []
    for i in range(N):
        recs.append(dict(env=VERSION, sim="kinsim", arm="kin_pgt", nav=nav, pkw=PKWS[nav], rep=rep_of[i], trail_seed=seed, split=split, speed=V,
                         people=int(bool(people_on)), outcome=outcome[i], success=outcome[i] == "success", t=t_end[i],
                         cap=cap, progress=float(min(maxprog[i], total)) / total, trail_len=total, hit_kind=hit_kind[i],
                         min_person_dist=float(min_pd[i]), soft_contacts=float(soft[i]), hold_s=float(hold_t[i] * ctl_every * dt),
                         people_desc=PV.describe(ppl) if i == 0 else None,
                         person_yield=dict(side_s=PS.side_t[i].round(2).tolist(), halt_s=PS.halt_t[i].round(2).tolist(),
                                           moved=PS.mv[i].round(2).tolist()) if PS is not None else None,
                         traj=trajs[i], plan=plan_log[i], wall_s=wall))
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trail_seed", type=int, required=True); ap.add_argument("--speed", type=float, required=True)
    ap.add_argument("--people", type=int, default=1); ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--rep0", type=int, default=0); ap.add_argument("--split", default=None)
    ap.add_argument("--out", required=True); ap.add_argument("--nav", default="lat", choices=list(PKWS))
    a = ap.parse_args()
    torch.set_num_threads(1)
    R = run(a.trail_seed, a.speed, a.people, a.reps, a.rep0, a.split, nav=a.nav)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a") as f:
        for r in R:
            f.write(json.dumps(r) + "\n")
    print(f"[kinsim] {a.trail_seed} V={a.speed} people={a.people} nav={a.nav}:", [(r["outcome"], round(r["progress"], 3), r["hit_kind"]) for r in R],
          f"wall {R[0]['wall_s']:.0f}s", flush=True)
