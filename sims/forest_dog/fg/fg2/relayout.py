"""Recompute the v2 layout of each seed; if its objects changed, drop that seed's collider / raster / trunk caches."""
import json, os, sys
from .common import CACHE
from .layout_v2 import make_layout_v2, split_of, LAY_DIR
for a in sys.argv[1:]:
    sd = int(a); sp = split_of(sd); f = os.path.join(LAY_DIR, f"{sp}_{sd}.json")
    old = json.load(open(f))["objects"] if os.path.exists(f) else None
    L = make_layout_v2(sd, use_cache=False)
    ch = old != L["objects"]
    if ch:
        for d in ("colliders_v2", "trunk_v2"):
            p = os.path.join(CACHE, d, f"{sp}_{sd}.npz")
            if os.path.exists(p): os.remove(p)
        for b in ("body", "person"):
            p = os.path.join(CACHE, "raster_v2", f"{b}_{sp}_{sd}.npz")
            if os.path.exists(p): os.remove(p)
    print(json.dumps(dict(seed=sd, changed=ch, n_moved=L["ground_v2"]["n_moved"], n_removed=L["ground_v2"]["n_removed"])), flush=True)
