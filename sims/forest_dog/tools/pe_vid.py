"""planner-eval clips from vipcl.py --video_dir pickles: onboard camera (top left), the arm's metric depth (top right, upper
half) and the plan in the robot frame with the commanded (v, w) (top right, lower half), chase camera below, text overlay.
usage: pe_vid.py OUT.mp4 a.pkl [--t0 S --dur 20]"""
import argparse
import math
import pickle
import subprocess

import numpy as np
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("pkl")
ap.add_argument("--t0", type=float, default=0.0); ap.add_argument("--dur", type=float, default=20.0)
a = ap.parse_args()
e = pickle.load(open(a.pkl, "rb"))
fr, ob = e["frames"], e.get("onboard") or [None] * len(e["frames"])
sel = [k for k, f in enumerate(fr) if a.t0 <= f[0] <= a.t0 + a.dur]
W, H = fr[0][1].shape[1], fr[0][1].shape[0]
PW = 320                                     # side panel width
ch = fr[0][4]
CH = 0 if ch is None else int(ch.shape[0] * (W + PW) / ch.shape[1])
out_w, out_h = W + PW, H + CH
out_w += out_w % 2; out_h += out_h % 2
dt = fr[1][0] - fr[0][0] if len(fr) > 1 else 0.05
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}",
                       "-r", str(round(1 / dt, 3)), "-i", "-", "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p",
                       "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)


def depth_img(d, w, h):
    d = np.nan_to_num(np.asarray(d, np.float32), nan=0.0, posinf=0.0)
    x = np.clip(d / 5.0, 0, 1)
    rgb = (np.stack([1 - x, 0.5 * (1 - np.abs(2 * x - 1)) + 0.25 * x, x], -1) * 255).astype(np.uint8)
    rgb[d <= 0] = 0
    return Image.fromarray(rgb).resize((w, h), Image.NEAREST)


last = None
for k in sel:
    t, fpv, vf, vl, chase = fr[k]
    o = ob[k] if k < len(ob) else None
    last = o or last
    can = Image.new("RGB", (out_w, out_h), (20, 20, 20))
    can.paste(Image.fromarray(np.ascontiguousarray(fpv)), (0, 0))
    ph = H // 2
    if last is not None:
        can.paste(depth_img(last["dep"], PW, ph), (W, 0))
        # plan in the robot frame: x forward up, y left; 6 m x 4.8 m view
        pl = Image.new("RGB", (PW, H - ph), (245, 245, 240)); d = ImageDraw.Draw(pl)
        sc = (H - ph - 10) / 6.0; cx, cy = PW // 2, H - ph - 5
        c, s = math.cos(last["yaw"]), math.sin(last["yaw"])
        P = np.asarray(last["plan"], np.float64) - np.asarray(last["pos"])[None]
        bx, by = c * P[:, 0] + s * P[:, 1], -s * P[:, 0] + c * P[:, 1]
        pts = [(cx - sc * yy, cy - sc * xx) for xx, yy in zip(bx, by)]
        for m in range(0, 7):
            d.line([(0, cy - sc * m), (PW, cy - sc * m)], fill=(215, 215, 210))
        if len(pts) > 1:
            d.line(pts, fill=(200, 40, 40), width=3)
        d.polygon([(cx, cy - 8), (cx - 5, cy + 4), (cx + 5, cy + 4)], fill=(30, 30, 30))
        cm = last.get("cmd")
        d.text((4, 4), "plan (robot frame, 1 m grid)" + (f"   cmd v {cm[0]:.2f} m/s  w {cm[1]:+.2f} rad/s" if cm else ""), fill=(0, 0, 0))
        can.paste(pl, (W, ph))
    dr = ImageDraw.Draw(can)
    dr.text((W + 4, 4), "metric depth (DA-V2), red 0 m .. blue 5 m", fill=(255, 255, 255))
    if chase is not None:
        can.paste(Image.fromarray(np.ascontiguousarray(chase)).resize((out_w, CH)), (0, H))
    txt = f"{e['arm']}  trail {e['trail_seed']}  t={t:5.2f}s  v_fwd {vf:+.2f} m/s"
    if k == sel[-1]:
        txt += f"  [{e['outcome']}]"
    dr.rectangle([0, 0, W, 16], fill=(0, 0, 0)); dr.text((4, 2), txt, fill=(255, 255, 255))
    ff.stdin.write(np.asarray(can).tobytes())
ff.stdin.close(); ff.wait()
print(a.out, len(sel), "frames")
