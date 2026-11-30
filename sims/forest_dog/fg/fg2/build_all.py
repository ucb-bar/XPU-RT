"""Build every forest_ground_v2 cache of a trail: layout, colliders, body / person rasters, trunk-test samples.
python -m fg2.build_all <seed> [<seed> ...]     (one line of stats per seed to stdout)"""
import json, sys, time
import numpy as np

from .layout_v2 import make_layout_v2
from . import colliders as FGC, raster_v2 as RV
from .outcome import TrunkTest

if __name__ == "__main__":
    for a in sys.argv[1:]:
        sd = int(a); t = time.time()
        L = make_layout_v2(sd); t1 = time.time() - t
        B = FGC.build(L); t2 = time.time() - t - t1
        RV.raster(L, "body"); RV.raster(L, "person"); t3 = time.time() - t - t1 - t2
        T = TrunkTest(L); t4 = time.time() - t - t1 - t2 - t3
        g = L["ground_v2"]
        print(json.dumps(dict(seed=sd, split=L["split"], n_moved=g["n_moved"], n_removed=g["n_removed"],
                              min_corridor_dist=g["min_corridor_dist"], coll_objs=int(len(B["obj_i"])), coll_tris=int(len(B["faces"])),
                              trunk_pts=int(len(T.P)), s_layout=round(t1), s_coll=round(t2), s_raster=round(t3), s_trunk=round(t4))),
              flush=True)
