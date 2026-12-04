"""Build every cache of a lang trail: scene, episodes, body / person rasters, trunk-test samples, and (--colliders 1)
the v2 collider shells (Isaac learned mode). python -m fl.prep [--colliders 1] seed ..."""
import sys, time
import fl  # noqa
from fg2 import raster_v2 as RV, colliders as FGC
from fg2.outcome import TrunkTest
from .layout_lang import make_scene, union_grid, split_of
from .episodes import build

if __name__ == "__main__":
    coll = "--colliders" in sys.argv and sys.argv[sys.argv.index("--colliders") + 1] == "1"
    seeds = [a for a in sys.argv[1:] if a.isdigit() and len(a) == 5]
    for a in seeds:
        t0 = time.time(); sd = int(a); sp = split_of(sd)
        lay = make_scene(sd, sp); E = build(sd, sp)
        union_grid(lay); RV.raster(lay, "body"); RV.raster(lay, "person"); TrunkTest(lay)
        if coll:
            union_grid(lay); FGC.build(lay)
        print(sd, f"{time.time() - t0:.0f}s", len(E["episodes"]), "episodes", E["notes"], flush=True)
