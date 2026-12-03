#!/usr/bin/env python3
"""planner-eval stage 0: open-loop replay of recorded closed-loop frames (vipcl --vip_dump_dir, every plan) through
every planner arm, on identical inputs (RGB, the arm's DA-V2 metric depth, its CLIPSeg class image, pose, goal).

Per arm and trail run: per-replan plan jitter and predicted out-of-bounds, host latency and MACs per plan.
  brg1 / brg2   rms change per replan of the world-frame bearing from the robot to the plan point 1.0 / 2.0 m of arc
                length ahead of the plan point nearest the robot (deg); the weave study's metric
  dlat          mean distance of the plan's first 3 m to the previous plan (m)
  poob_pts      share of plan points in the first 3 m outside the trail (layout geometry: distance to the main trail /
                spur centreline > half width w(s) / 2)
  poob_plans    share of plans with any such point
  off_mean / off_abs   signed / absolute centreline offset of the plan points (m; descriptive)
  ms            median host latency per plan (planner + post-processing; fp32, CUDA-synchronised)
Usage: lp_replay.py --dumps DIR --arms @arms.json --out out.json [--trails 10001,10002]
"""
import argparse, glob, json, math, os, re, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lp_plan as LPM

ap = argparse.ArgumentParser()
ap.add_argument("--dumps", required=True); ap.add_argument("--arms", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--trails", default=""); ap.add_argument("--layouts", default=os.environ.get("FG_ROOT", "/scratch2/dima/forest_ground") + "/cache/layouts_v2")
ap.add_argument("--max_frames", type=int, default=100000); ap.add_argument("--macs", type=int, default=1)
ap.add_argument("--save_paths", default="", help="npz with every arm's world paths (for figures)")
args = ap.parse_args()
ARMS = json.load(open(args.arms[1:])) if args.arms.startswith("@") else json.loads(args.arms)
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)


class Bounds:
    def __init__(self, lay):
        from scipy.spatial import cKDTree
        self.parts = []
        for key in ("trail", "spur"):
            t = lay.get(key)
            if not t: continue
            s = np.asarray(t["s"]); ss = np.arange(0, s[-1], 0.02)
            xy = np.stack([np.interp(ss, s, t["x"]), np.interp(ss, s, t["y"])], 1); w = np.interp(ss, s, t["w"])
            self.parts.append((cKDTree(xy), w, xy, ss))

    def excess(self, P):
        """distance beyond the nearest trail edge (m; > 0 out of bounds), signed main-trail offset (m)."""
        P = np.asarray(P)[:, :2]; best = np.full(len(P), np.inf); off = None
        for k, (kd, w, xy, ss) in enumerate(self.parts):
            d, j = kd.query(P); best = np.minimum(best, d - w[j] / 2)
            if k == 0:
                j2 = np.clip(j + 1, 0, len(xy) - 1); j1 = np.clip(j2 - 1, 0, len(xy) - 1)
                tg = xy[j2] - xy[j1]; tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
                rel = P - xy[j]; off = tg[:, 0] * rel[:, 1] - tg[:, 1] * rel[:, 0]
        return best, off


def quatR(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def load_frames(files):
    F = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        F.append({k: z[k] for k in ("rgb", "duse", "cuse", "path_w", "goal_cam", "cam_pos", "cam_q", "base_p", "base_q", "t", "K", "trail_seed")})
    F.sort(key=lambda d: float(d["t"]))
    return F


def sync():
    if dev.startswith("cuda"): torch.cuda.synchronize()


groups = {}
for f in sorted(glob.glob(os.path.join(args.dumps, "**", "d_*.npz"), recursive=True)):
    m = re.match(r"d_(\d+)_p(\d)_e(\d+)_(.+)_t[\d.]+\.npz", os.path.basename(f))
    if not m: continue
    if args.trails and m.group(1) not in args.trails.split(","): continue
    groups.setdefault((int(m.group(1)), int(m.group(3)), os.path.dirname(f)), []).append(f)
print("[replay] groups", {k: len(v) for k, v in groups.items()}, flush=True)

VIPM = None
NETS = {}
results, paths_out = [], {}
for (seed, env, dd), files in sorted(groups.items()):
    F = load_frames(files)[:args.max_frames]
    split = "train" if 10000 <= seed < 12000 else "test"
    B = Bounds(json.load(open(os.path.join(args.layouts, f"{split}_{seed}.json"))))
    K = F[0]["K"]; G = LPM.Ground(K, H=F[0]["rgb"].shape[0], W=F[0]["rgb"].shape[1])
    print(f"[replay] trail {seed} env {env} frames {len(F)} t {float(F[0]['t']):.1f}-{float(F[-1]['t']):.1f}", flush=True)
    for arm in ARMS:
        S = dict(dict(planner="vip", guide="inpaint", rerank=0, smooth=0.0, spline=0, mppi=0), **arm.get("lp", {}))
        kind = S["planner"]
        if kind == "vip" and S.get("rerun") and VIPM is None:
            import vip_model as VM
            VIPM = VM.VIP(os.environ["VIP_MODEL"], dev)
        if kind != "vip" and kind not in NETS:
            NETS[kind] = LPM.XNavDP(device=dev) if kind == "xnavdp" else LPM.OmniEdge(device=dev) if kind == "omni" else LPM.MBRA(device=dev)
        net = NETS.get(kind)
        if net is not None:
            if kind == "xnavdp": net.state.pop(env, None)
            else: net.reset(env)
        post = LPM.Post(); rng = np.random.RandomState(0)
        Ws, poses, ms = [], [], []
        for fr in F:
            pos = fr["base_p"].astype(np.float64); yw = LPM.yaw_of(fr["base_q"]); Rt = LPM.tilt_R(fr["base_q"])
            gw = fr["cam_pos"] + quatR(fr["cam_q"]) @ fr["goal_cam"].astype(np.float64)
            gb = LPM.world_to_body(gw[None], pos, yw)[0]; goal = np.array([gb[0], gb[1], -0.3])
            gz = float(fr["cam_pos"][2]) - 0.35
            h = 0.35 if not np.isfinite(gz) else 0.35
            rgb = fr["rgb"][None]; dep = fr["duse"].astype(np.float32)[None]; sem = fr["cuse"]
            sync(); t0 = time.perf_counter()
            if kind == "vip":
                if S.get("rerun"):
                    import vip_sem as VS
                    Dt = torch.as_tensor(dep[:, None], device=dev); St = torch.as_tensor(VS.PALETTE[sem][None], device=dev).permute(0, 3, 1, 2).float()
                    _, pth, _ = VIPM.plan(Dt, St, torch.as_tensor(fr["goal_cam"][None], device=dev).float())
                    Rc = quatR(fr["cam_q"]); Pw = (pth[0].cpu().numpy() @ Rc.T + fr["cam_pos"])[:, :2]
                else:
                    Pw = fr["path_w"][:, :2]
            elif kind == "xnavdp":
                P, info = net.plan([env], rgb, dep, goal[None], [(pos, yw)], guide=S["guide"], sem=sem[None], ground=G,
                                   hcam=[h], tilts=[Rt], rerank=S["rerank"])[0]
                Pw = LPM.body_to_world(P, pos, yw)[:, :2]
            else:
                P, _ = net.plan([env], rgb, goal[None])[0]
                Pw = LPM.body_to_world(P, pos, yw)[:, :2]
            if S["smooth"] > 0: Pw = post.smooth(env, float(fr["t"]), Pw, float(S["smooth"]), pos)
            if S["spline"]: Pw = LPM.Post.spline(Pw)
            if S["mppi"]:
                Pb, _ = post.mppi_refine(env, LPM.world_to_body(Pw, pos, yw), goal[:2], sem, G, h, Rt, float(arm.get("speed", 1.0)), rng=rng)
                Pw = LPM.body_to_world(Pb, pos, yw)[:, :2]
            sync(); ms.append(1e3 * (time.perf_counter() - t0))
            Ws.append(Pw); poses.append((pos[:2].copy(), yw))
        # metrics
        from scipy.spatial import cKDTree
        b1, b2, dl, pp_pts, pp_any, offs, offa, exm = [], [], [], [], [], [], [], []
        prev = None
        for (pos, yw), Pw in zip(poses, Ws):
            j = int(np.argmin(np.hypot(Pw[:, 0] - pos[0], Pw[:, 1] - pos[1])))
            Q = np.vstack([Pw[j:]])
            q1, q2 = LPM.point_at_arc(Q, 1.0), LPM.point_at_arc(Q, 2.0)
            br = (math.atan2(q1[1] - pos[1], q1[0] - pos[0]), math.atan2(q2[1] - pos[1], q2[0] - pos[0]))
            A3 = LPM.arc_resample(Q, 0.1, 3.0)
            ex, off = B.excess(A3)
            pp_pts.append(float(np.mean(ex > 0))); pp_any.append(float(np.any(ex > 0))); exm.append(float(np.max(ex)))
            offs.append(float(np.mean(off))); offa.append(float(np.mean(np.abs(off))))
            if prev is not None:
                pb, pq = prev
                wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
                b1.append(wrap(br[0] - pb[0])); b2.append(wrap(br[1] - pb[1]))
                dl.append(float(np.mean(cKDTree(LPM.arc_resample(pq, 0.05)).query(A3)[0])))
            prev = (br, Q)
        r = dict(arm=arm["name"], trail=seed, env=env, n=len(Ws),
                 brg1=float(np.degrees(np.sqrt(np.mean(np.square(b1))))), brg2=float(np.degrees(np.sqrt(np.mean(np.square(b2))))),
                 dlat=float(np.mean(dl)), poob_pts=float(np.mean(pp_pts)), poob_plans=float(np.mean(pp_any)),
                 oob_excess_p95=float(np.percentile(exm, 95)), off_mean=float(np.mean(offs)), off_abs=float(np.mean(offa)),
                 ms_med=float(np.median(ms[3:] if len(ms) > 5 else ms)), ms_p95=float(np.percentile(ms[3:] if len(ms) > 5 else ms, 95)))
        results.append(r)
        print("[replay]", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
        if args.save_paths:
            paths_out[f"{seed}_{env}_{arm['name']}"] = np.array([np.pad(LPM.arc_resample(w, 0.25, 5.0), ((0, max(0, 21 - len(LPM.arc_resample(w, 0.25, 5.0)))), (0, 0)), mode="edge")[:21] for w in Ws], np.float32)
            paths_out[f"{seed}_{env}_pose"] = np.array([[p[0], p[1], y] for p, y in poses], np.float32)
        json.dump(dict(results=results), open(args.out, "w"), indent=1)

# MACs per plan (one frame, batch 1); perception networks counted separately
macs = {}
if args.macs and groups:
    fr = load_frames(sorted(groups.items())[0][1][:20])[-1]
    rgb = fr["rgb"][None]; dep = fr["duse"].astype(np.float32)[None]
    pos = fr["base_p"].astype(np.float64); yw = LPM.yaw_of(fr["base_q"])
    goal = np.array([[5.0, 0.0, -0.3]]); G = LPM.Ground(fr["K"], H=rgb.shape[1], W=rgb.shape[2])
    for kind, net in NETS.items():
        if kind == "xnavdp":
            for g_ in ("none", "inpaint"):
                macs[f"xnavdp_{g_}"] = LPM.count_macs(lambda: net.plan([99], rgb, dep, goal, [(pos, yw)], guide=g_)) / 1e9
        elif kind == "omni":
            macs["omni"] = LPM.count_macs(lambda: net.plan([99], rgb, goal)) / 1e9
        elif kind == "mbra":
            macs["mbra"] = LPM.onnx_macs(os.path.join(LPM.LP_WEIGHTS, "zoo_mbra", "mbra.onnx"), {"obs_images": [1, 18, 96, 96], "goal_pose": [1, 4]}) / 1e9
    try:
        import vip_model as VM, vip_sem as VS
        VIPM = VIPM or VM.VIP(os.environ["VIP_MODEL"], dev)
        Dt = torch.as_tensor(dep[:, None], device=dev); St = torch.as_tensor(VS.PALETTE[fr["cuse"]][None], device=dev).permute(0, 3, 1, 2).float()
        macs["viplanner"] = LPM.count_macs(lambda: VIPM.plan(Dt, St, torch.as_tensor(fr["goal_cam"][None], device=dev).float())) / 1e9
        import vip_rungs as VR
        rg = torch.as_tensor(rgb, device=dev)
        d2 = VR.DAV2F(dev, hw=(252, 448)); macs["dav2_252x448"] = LPM.count_macs(lambda: d2(rg)) / 1e9
        cs = VR.ClipSegLR(dev, 160, "p4"); macs["clipseg_160_p4"] = LPM.count_macs(lambda: cs(rg)) / 1e9
    except Exception as e:
        print("[replay] macs for vip / perception failed:", repr(e), flush=True)
    print("[replay] GMAC per plan", json.dumps({k: round(v, 3) for k, v in macs.items()}), flush=True)
json.dump(dict(results=results, gmac=macs, arms=ARMS, dev=torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu"), open(args.out, "w"), indent=1)
if args.save_paths and paths_out:
    np.savez_compressed(args.save_paths, **paths_out)
print("[replay] DONE", flush=True)
