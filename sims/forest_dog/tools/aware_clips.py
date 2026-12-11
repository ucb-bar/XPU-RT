"""Encounter clips from vipcl.py --video_dir pickles (forest-dyn-aware).

usage: aware_clips.py RUN.jsonl VIDEO_DIR OUT_DIR [--pre 4] [--post 3]
For every video pickle of the run (vid_s<trail>_<arm>_r<rep>.pkl) and every fired dynamic agent of that episode, writes
OUT_DIR/<trail>_<arm>_<kind><j>_W<warning s>_<coll|ok>.mp4: FPV on top, chase camera below, from the agent's closest
approach - pre to + post s, with a text line (arm, agent kind, time, commanded forward speed, clearance to the agent at
closest approach, collision).
"""
import argparse, glob, json, os, pickle, re, subprocess
import numpy as np
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("vdir"); ap.add_argument("out")
ap.add_argument("--pre", type=float, default=4.0); ap.add_argument("--post", type=float, default=3.0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
recs = [json.loads(l) for l in open(a.run) if l.strip()]
agents = next(r["dyn"]["agents"] for r in recs if r.get("dyn") and r["dyn"].get("agents"))
for pk in sorted(glob.glob(os.path.join(a.vdir, "vid_s*.pkl"))):
    e = pickle.load(open(pk, "rb"))
    r = next((r for r in recs if r["arm"] == e["arm"] and r["trail_seed"] == e["trail_seed"]), None)
    if r is None:
        continue
    fr = e["frames"]; ts = np.array([f[0] for f in fr])
    for j, (ag, en) in enumerate(zip(agents, r["dyn"]["enc"])):
        if not en["fired"] or en["t_min"] is None:
            continue
        W = (en["t_conf_nom"] - en["t_vis"]) if en.get("t_vis") is not None else float("nan")
        sel = np.nonzero((ts >= en["t_min"] - a.pre) & (ts <= en["t_min"] + a.post))[0]
        if len(sel) < 5:
            continue
        name = f"{e['trail_seed']}_{e['arm']}_{ag['kind']}{j}_W{W:.1f}_{'coll' if en['coll'] else 'ok'}.mp4"
        fps = round(1.0 / max(1e-3, ts[1] - ts[0]), 3)
        f0 = fr[sel[0]]; img0 = np.concatenate([f0[1], f0[4]], 0) if f0[4] is not None else f0[1]
        H, Wd = img0.shape[:2]
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Wd}x{H}",
                               "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p",
                               "-movflags", "+faststart", os.path.join(a.out, name)], stdin=subprocess.PIPE)
        for k in sel:
            t, fpv, vf, vl, ch = fr[k]
            img = np.concatenate([fpv, ch], 0) if ch is not None else fpv
            im = Image.fromarray(np.ascontiguousarray(img)); d = ImageDraw.Draw(im)
            txt = (f"{e['arm']} seed {e['trail_seed']} {ag['kind']} #{j} t={t:5.2f}s v_cmd {vf:+.2f} m/s | "
                   f"closest {en['min_clear']:+.2f} m at {en['t_min']:.1f}s, W {W:.1f}s, {'COLLISION' if en['coll'] else 'no collision'}")
            d.rectangle([0, 0, Wd, 16], fill=(0, 0, 0)); d.text((4, 2), txt, fill=(255, 255, 255))
            ff.stdin.write(np.asarray(im).tobytes())
        ff.stdin.close(); ff.wait()
        print(name, len(sel), "frames")
    del e, fr
