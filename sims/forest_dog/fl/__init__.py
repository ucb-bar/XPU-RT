"""forest_ground_lang_v1 (copied from the forest_lang study code, fl/; XPU-RT port: FPR_CODE from riskybird-sim): language-conditioned navigation on the forest_ground_v2 trail world (forest_lang study).

Paths (environment variables, garden defaults):
  FL_ROOT   this study's root                          default /scratch2/dima/forest_lang
  FG_ROOT   root whose cache/ receives the fg2 derived caches of lang layouts (raster_v2, trunk_v2, colliders_v2)
            default $FL_ROOT/fgroot (never forest_ground's own cache)
  FG_MESHES rendered-mesh samples                       default $FL_ROOT/cache/meshes (links to forest_ground's C167
            samples + the grass samples extracted here)
"""
import os
import sys

FL_ROOT = os.environ.setdefault("FL_ROOT", "/scratch2/dima/forest_lang")
os.environ.setdefault("FG_ROOT", os.path.join(FL_ROOT, "fgroot"))
os.environ.setdefault("FG_MESHES", os.path.join(FL_ROOT, "cache", "meshes"))
# XPU-RT port (sims/forest_dog/fl): fpr from riskybird-sim forest-trail, as fg2
os.environ.setdefault("FPR_CODE", os.path.join(os.environ.get("RISKYBIRD_SIM", ""), "riskybird_sim", "forest"))
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
VERSION = "forest_ground_lang_v1"
CACHE = os.path.join(FL_ROOT, "cache", "lang_v1")
