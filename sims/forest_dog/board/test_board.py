"""End-to-end check of sims/forest_dog/harness/vip_board.py against the host networks on the 24 held-out vipCY frames,
through a live vqserve session. $BOARD_CMD connects to it, e.g. "socat - UNIX-CONNECT:$VQ_SOCK" once submit_serve.sh's
job is serving. Frames: $VQ_DATA/models/frames.npz (export.py)."""
import os, sys, json, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "harness"))
import vip_perc as VP, vip_model as VM, vip_safety as VSF, vip_board as VB, vip_sem as VS
torch.set_grad_enabled(False)
dev = "cpu"
z = np.load(os.path.join(os.environ["VQ_DATA"], "models", "frames.npz")); EV = torch.from_numpy(z["ev"])
B = VB.BoardClient(os.environ["BOARD_CMD"])
hc, bc = VP.ClipSegMulti(dev, "p3"), VB.BoardClipSeg(B, "p3", dev=dev)
hd, bd = VP.DAV2(dev, hw=(252, 448), half=False), VB.BoardDAV2(B, hw=(252, 448), dev=dev)
hv = VM.VIP(os.environ["VIP_MODEL"], dev); bv = VB.BoardVIP(hv, B)
hy = VSF.Detector("yolov8n@320", dev); by = VB.BoardDetector(B, os.environ["YOLO_WEIGHTS"], 320)
PAL = torch.tensor(VS.PALETTE, dtype=torch.float32)
R = dict(seg_agree=[], dep_absrel=[], kp_err=[], end_err=[], yolo_n=[], ms={k: [] for k in ("seg", "dep", "vip", "yolo")}, rtt=[])
for i in range(len(EV)):
    x = EV[i:i + 1]
    t0 = B.rtt; n0 = B.n
    cs_h, cs_b = hc(x), bc(x); R["ms"]["seg"] += bc.take_ms()
    d_h, d_b = hd(x), bd(x); R["ms"]["dep"] += bd.take_ms()
    R["seg_agree"].append(float((cs_h == cs_b).float().mean()))
    R["dep_absrel"].append(float(((d_b - d_h).abs() / d_h.clamp_min(1e-3)).mean()))
    dep = d_h * 0.1049; sem = PAL[cs_h.long()].permute(0, 3, 1, 2); g = torch.tensor([[7.0, 1.0 - 0.1 * i, 0.0]])
    kh, ph, fh = hv.plan(dep[:, None], sem, g); kb, pb, fb = bv.plan(dep[:, None], sem, g); R["ms"]["vip"] += bv.take_ms()
    R["kp_err"].append(float((kh - kb).norm(dim=-1).mean())); R["end_err"].append(float((ph[0, -1] - pb[0, -1]).norm()))
    yh, yb = hy(x, 0.25)[0], by(x, 0.25)[0]; R["ms"]["yolo"] += by.take_ms()
    R["yolo_n"].append((len(yh), len(yb)))
    R["rtt"].append(B.rtt - t0)
B.close()
print(json.dumps(dict(
    seg_pixel_agreement=round(np.mean(R["seg_agree"]), 4), dep_absrel=round(np.mean(R["dep_absrel"]), 4),
    vip_kp_err_m=round(np.mean(R["kp_err"]), 4), vip_path_end_err_m=round(np.mean(R["end_err"]), 4),
    yolo_persons_host_vs_board=[int(sum(a for a, _ in R["yolo_n"])), int(sum(b for _, b in R["yolo_n"]))],
    board_exec_ms_median={k: round(float(np.median(v)), 2) for k, v in R["ms"].items()},
    chain_ms_median=round(float(np.median([sum(R["ms"][k][i] for k in R["ms"]) for i in range(len(EV))])), 2),
    link_rtt_per_frame_ms_median=round(float(np.median(R["rtt"])), 1), ping_ms=round(B.ping_ms, 1)), indent=1))
