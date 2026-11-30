"""Clearance raster for a ground robot: swnav/geo.py's raster recomputed at trunk heights (0.10, 0.20, 0.30 m above
the terrain instead of 0.9-1.1 m) over the RIGID obstacle kinds only (tree, shrub, log, stump, rock, roots: the kinds
that end a dog episode). geo.py itself is imported unchanged; only its module constants are overridden here.
  raster(seed, split) / Field as geo.   python geo_dog.py <seed> ...   (prints trail-blocking statistics)
"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(os.path.dirname(HERE), "swnav"), os.path.join(os.environ.get("RB_FOREST2", ""), "swnav")):
    if os.path.isdir(p) and p not in sys.path: sys.path.insert(0, p)
import geo as _geo
RIGID = ("tree", "shrub", "log", "stump", "rock", "roots")
HEIGHTS = (0.10, 0.20, 0.30)
CACHE = os.environ.get("DOG_CACHE", os.path.join(os.path.dirname(HERE), "dl_cache_dog") if os.path.basename(os.path.dirname(HERE)) == "f2" else "/scratch2/dima/diffuseloco_forest/cache_dog")
Field = _geo.Field

class _Info:
    def __init__(self, info):
        self.__dict__.update(info.__dict__)
        self.layout = dict(info.layout, obstacles=[o for o in info.layout["obstacles"] if o.get("kind", "tree") in RIGID])
        self.ground_z = info.ground_z

def raster(seed, split=None):
    split = split or _geo.split_of(seed)
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f"rasterdog_{split}_{seed}.npz")
    if os.path.exists(f):
        d = np.load(f); return dict(x0=float(d["x0"]), y0=float(d["y0"]), res=float(d["res"]), C=d["C"], G=d["G"], M=d["M"])
    h0 = _geo.HEIGHTS; _geo.HEIGHTS = HEIGHTS
    try: R = _geo._compute(_Info(_geo.layout(seed, split)))
    finally: _geo.HEIGHTS = h0
    np.savez_compressed(f, **R); return R

if __name__ == "__main__":
    import time
    for sd in [int(a) for a in sys.argv[1:]]:
        t = time.time(); R = raster(sd); F = Field(R); info = _geo.layout(sd)
        xy = np.asarray(info.geom.tr.xy); c = F(xy[:, 0], xy[:, 1])
        # widest free lateral offset search: is there any offset within +-0.9 m with clearance >= 0.25 m at each station?
        tr = info.geom.tr; th = np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0])); nx, ny = -np.sin(th), np.cos(th)
        best = np.max([F(xy[:, 0] + o * nx, xy[:, 1] + o * ny) for o in np.arange(-0.9, 0.91, 0.1)], 0)
        kinds = {}
        for o in info.layout["objects"]:
            kinds[o["kind"]] = kinds.get(o["kind"], 0) + 1
        print(sd, f"{time.time() - t:.0f}s len {xy.shape[0] * 0.25:.0f} m; centreline clearance min {c.min():.2f} frac<0.15 {np.mean(c < 0.15):.3f} frac<0.30 {np.mean(c < 0.30):.3f}; "
              f"best offset within +-0.9 m: min {best.min():.2f} frac<0.25 {np.mean(best < 0.25):.3f}", flush=True)
