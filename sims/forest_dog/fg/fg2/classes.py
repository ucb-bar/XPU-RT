"""Object classes of forest_ground_v2: one table used by the PhysX colliders, the planner raster, the obstacle outcome,
the trail-clearance rule and the people's clearance.

rigid (obstacle; PhysX collider; in the raster; trunk contact = obstacle outcome; cleared from the trail corridor):
  tree, shrub, log, stump, rock, roots (every size), and undergrowth saplings (fir_sapling*, pine_sapling_small*)
  whose rendered height (catalog height x scale) is >= SAPLING_RIGID_H.
soft (passable: no collider, not in the raster, contact counted as `soft_contacts`, never a failure):
  ferns (fern_02*, nv_Japanese_Painted_Fern), saplings below SAPLING_RIGID_H, groundcover (all grasses, incl. tall
  switchgrass / prairie dropseed), litter (leaf clusters, dry branches, moss).
"""
import json
from functools import lru_cache

from .common import SAPLING_RIGID_H, fpr_path

RIGID_KINDS = ("tree", "shrub", "log", "stump", "rock", "roots")
SAPLINGS = ("fir_sapling__", "pine_sapling_small__")


@lru_cache(None)
def catalog():
    fpr_path()
    from fpr.layout import load_catalog
    return load_catalog()


def obj_class(kind, aid, scale):
    """'rigid' or 'soft' for a placed object (kind, asset id, scale)."""
    if kind in RIGID_KINDS:
        return "rigid"
    if kind == "undergrowth" and aid.startswith(SAPLINGS):
        return "rigid" if catalog()[aid]["height"] * scale >= SAPLING_RIGID_H else "soft"
    return "soft"


def split_obstacles(lay):
    """(rigid obstacle entries, soft obstacle entries) of a layout's `obstacles` list (entries with an `i` index)."""
    objs = lay["objects"]
    rig, soft = [], []
    for o in lay["obstacles"]:
        ob = objs[o["i"]]
        (rig if obj_class(o["kind"], o["id"], ob["scale"]) == "rigid" else soft).append(o)
    return rig, soft


RULE_TEXT = __doc__
