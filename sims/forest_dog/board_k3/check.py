"""K3 counterpart of ../board/test_board.py: checks every network the live k3serve session offers (clip, da2, vipl,
yolo; missing ones are skipped) against the host networks on the 24 held-out vipCY frames. $BOARD_CMD connects to the
session ("socat - UNIX-CONNECT:$K3_SOCK"); frames from $VQ_DATA/models/frames.npz (export.py)."""
import os, sys, json, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "harness"))
import vip_perc as VP, vip_model as VM, vip_safety as VSF, vip_board as VB, vip_sem as VS
torch.set_grad_enabled(False)
dev = "cpu"
z = np.load(os.path.join(os.environ["VQ_DATA"], "models", "frames.npz")); EV = torch.from_numpy(z["ev"])
N = int(os.environ.get("CHECK_N", len(EV)))
B = VB.BoardClient(os.environ["BOARD_CMD"]); have = set(B.models)
hc = VP.ClipSegMulti(dev, "p3"); bc = VB.BoardClipSeg(B, "p3", dev=dev) if "clip" in have else None
hd = VP.DAV2(dev, hw=(252, 448), half=False); bd = VB.BoardDAV2(B, hw=(252, 448), dev=dev) if "da2" in have else None
hv = VM.VIP(os.environ["VIP_MODEL"], dev); bv = VB.BoardVIP(hv, B) if "vipl" in have else None
hy = VSF.Detector("yolov8n@320", dev); by = VB.BoardDetector(B, os.environ["YOLO_WEIGHTS"], 320) if "yolo" in have else None
PAL = torch.tensor(VS.PALETTE, dtype=torch.float32)
R = dict(seg_agree=[], dep_absrel=[], kp_err=[], end_err=[], yolo_n=[], ms={k: [] for k in ("seg", "dep", "vip", "yolo")})
for i in range(N):
    x = EV[i:i + 1]
    cs_h = hc(x)
    if bc: cs_b = bc(x); R["ms"]["seg"] += bc.take_ms(); R["seg_agree"].append(float((cs_h == cs_b).float().mean()))
    d_h = hd(x)
    if bd: d_b = bd(x); R["ms"]["dep"] += bd.take_ms(); R["dep_absrel"].append(float(((d_b - d_h).abs() / d_h.clamp_min(1e-3)).mean()))
    if bv:
        dep = d_h * 0.1049; sem = PAL[cs_h.long()].permute(0, 3, 1, 2); g = torch.tensor([[7.0, 1.0 - 0.1 * i, 0.0]])
        kh, ph, fh = hv.plan(dep[:, None], sem, g); kb, pb, fb = bv.plan(dep[:, None], sem, g); R["ms"]["vip"] += bv.take_ms()
        R["kp_err"].append(float((kh - kb).norm(dim=-1).mean())); R["end_err"].append(float((ph[0, -1] - pb[0, -1]).norm()))
    if by: yh, yb = hy(x, 0.25)[0], by(x, 0.25)[0]; R["ms"]["yolo"] += by.take_ms(); R["yolo_n"].append((len(yh), len(yb)))
    print(f"frame {i} done", file=sys.stderr, flush=True)
B.close()
m = lambda v: round(float(np.mean(v)), 4) if v else None
print(json.dumps(dict(models=sorted(have), frames=N, seg_pixel_agreement=m(R["seg_agree"]), dep_absrel=m(R["dep_absrel"]),
    vip_kp_err_m=m(R["kp_err"]), vip_path_end_err_m=m(R["end_err"]),
    yolo_persons_host_vs_board=[int(sum(a for a, _ in R["yolo_n"])), int(sum(b for _, b in R["yolo_n"]))] if R["yolo_n"] else None,
    board_exec_ms_median={k: round(float(np.median(v)), 2) for k, v in R["ms"].items() if v}, ping_ms=round(B.ping_ms, 1)), indent=1))
