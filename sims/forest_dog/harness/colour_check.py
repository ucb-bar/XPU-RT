"""colour_check.py: basic-colour naming of a detector box (no learning, generic HSV ranges of the basic colour terms).

name(rgb, box) -> the dominant basic colour name among the box's central 50 % pixels: saturated pixels are binned by
hue (red < 15 deg or >= 340, orange 15-40, yellow 40-70, green 70-170, blue 170-260, purple/pink 260-340), unsaturated
ones into white (V >= 0.75), grey, black (V < 0.2); brown = orange/red hue at V < 0.45. The bins are textbook hue
ranges, not fitted to the scene.
filter_dets(rgb, dets, phrase) keeps the boxes whose dominant colour matches the phrase's colour word (phrases without
a basic colour word pass unchanged).
python colour_check.py NAME  -> per-frame metrics of the grounder's predictions after the colour filter
"""
import numpy as np

COL = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "white", "grey", "black", "brown")


def name(rgb, box):
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, x1 = max(0, x0), min(W, x1); y0, y1 = max(0, y0), min(H, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    dx, dy = (x1 - x0) // 4, (y1 - y0) // 4
    p = rgb[y0 + dy: y1 - dy, x0 + dx: x1 - dx].reshape(-1, 3).astype(np.float32) / 255.0
    if len(p) == 0:
        return None
    mx, mn = p.max(1), p.min(1); v = mx; s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    r, g, b = p[:, 0], p[:, 1], p[:, 2]
    d = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    lab = np.full(len(p), "grey", dtype=object)
    sat = (s >= 0.35) & (v >= 0.2)
    lab[sat & ((h < 15) | (h >= 340))] = "red"; lab[sat & (h >= 15) & (h < 40)] = "orange"
    lab[sat & (h >= 40) & (h < 70)] = "yellow"; lab[sat & (h >= 70) & (h < 170)] = "green"
    lab[sat & (h >= 170) & (h < 260)] = "blue"; lab[sat & (h >= 260) & (h < 340)] = "purple"
    lab[sat & (v < 0.45) & ((h < 40) | (h >= 340))] = "brown"
    lab[~sat & (v >= 0.75)] = "white"; lab[~sat & (v < 0.2)] = "black"
    u, c = np.unique(lab, return_counts=True)
    order = np.argsort(-c)
    # ignore background-like greens / greys / blacks / browns when a saturated object colour covers >= 15 %
    for k in order:
        if u[k] in ("red", "orange", "yellow", "blue", "purple", "pink", "white") and c[k] >= 0.15 * len(p):
            return str(u[k])
    return str(u[order[0]])


def phrase_colour(phrase):
    w = phrase.split()
    return w[0] if w and w[0] in COL else None


def filter_dets(rgb, dets, phrase):
    c = phrase_colour(phrase)
    if c is None:
        return dets
    return [(s, b) for s, b in dets if name(rgb, b) == c]


if __name__ == "__main__":
    import json, sys, os, cv2
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import ground_metrics as GM
    F = GM.frames(); n = sys.argv[1]
    out = open(f"/scratch2/dima/lang_event/results/pred_{n}col.jsonl", "w")
    for l in open(f"/scratch2/dima/lang_event/results/pred_{n}.jsonl"):
        p = json.loads(l); rgb = cv2.imread(p["jpg"])[..., ::-1]
        p["top"] = [list(x) for x in filter_dets(rgb, [tuple(t) for t in p["top"]], p["phrase"])]
        out.write(json.dumps(p) + "\n")
    out.close()
    import shutil
    src = f"/scratch2/dima/lang_event/results/compute_{n}.json"
    if os.path.exists(src):
        shutil.copy(src, f"/scratch2/dima/lang_event/results/compute_{n}col.json")
    print("wrote", f"pred_{n}col.jsonl")
