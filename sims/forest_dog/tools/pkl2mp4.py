"""Convert vipcl.py --video_dir pickles to mp4: FPV on top, chase cam below, with a text overlay.
usage: pkl2mp4.py a.pkl [b.pkl ...]   (writes a.mp4 next to each pkl)"""
import pickle, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

for path in sys.argv[1:]:
    e = pickle.load(open(path, "rb"))
    fr = e["frames"]
    dt = fr[1][0] - fr[0][0] if len(fr) > 1 else 0.04
    fps = round(1 / dt, 3)
    W = fr[0][1].shape[1]
    H = fr[0][1].shape[0] + (fr[0][4].shape[0] if fr[0][4] is not None else 0)
    out = path[:-4] + ".mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20",
                           "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out],
                          stdin=subprocess.PIPE)
    for k, (t, fpv, vf, vl, chase) in enumerate(fr):
        img = np.concatenate([fpv, chase], 0) if chase is not None else fpv
        im = Image.fromarray(np.ascontiguousarray(img)); d = ImageDraw.Draw(im)
        txt = f"{e['arm']} r{e['rep']}  seed {e['trail_seed']}  t={t:5.2f}s  v_fwd {vf:+.2f}  v_lat {vl:+.2f} m/s"
        if k == len(fr) - 1:
            txt += f"  [{e['outcome']}]"
        d.rectangle([0, 0, W, 16], fill=(0, 0, 0)); d.text((4, 2), txt, fill=(255, 255, 255))
        ff.stdin.write(np.asarray(im).tobytes())
    ff.stdin.close(); ff.wait()
    print(out, len(fr), "frames", fps, "fps", e["outcome"], flush=True)
    del e, fr
