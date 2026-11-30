"""forest_ground_v2: shared paths and constants (one place; every module imports from here).

Paths default to garden's /scratch2 layout and are overridden by environment variables on other hosts:
  FG_ROOT     this study's root (code, cache)            default /scratch2/dima/forest_ground
  FPR_CODE    forest_photoreal/code (fpr package)         default /scratch2/dima/forest_photoreal/code
  FG_MESHES   rendered-mesh surface samples (C167 format) default $FG_ROOT/cache/meshes
"""
import os

VERSION = "forest_ground_v2"
FG_ROOT = os.environ.get("FG_ROOT", "/scratch2/dima/forest_ground")
FPR_CODE = os.environ.get("FPR_CODE", os.path.join(os.environ.get("RISKYBIRD_SIM", ""), "riskybird_sim", "forest"))  # XPU-RT port: fpr from riskybird-sim forest-trail
MESHES = os.environ.get("FG_MESHES", os.path.join(FG_ROOT, "cache", "meshes"))
CACHE = os.path.join(FG_ROOT, "cache")

# ---- the one body band used by the clearance rule (C) and the planner raster (B)
BAND = (0.10, 0.50)          # m above the local terrain
# ---- clearance rule (C)
D_CLEAR = 0.40               # m: no rigid rendered surface in BAND closer than this (horizontal) to the centreline
MOVE_STEP = 0.05             # m, outward translation step of an offending object
MOVE_MAX = 3.0               # m, larger move needed -> the object is removed
END_EXT = 8.0                # m: the corridor continues this far past the trail end (A2)
# ---- soft / rigid rule (B)
SAPLING_RIGID_H = 0.60       # m rendered height: saplings at or above are rigid obstacles, below are soft
# ---- colliders (B)
COLL_VOX = 0.03              # m voxel of the collider shell built from the rendered surface samples
COLL_ZTOP = 0.80             # m above the local terrain: collider geometry kept below this
COLL_CORRIDOR = 6.0          # m lateral from the centreline: objects reaching inside get colliders
# ---- planner raster (B)
RASTER_RES = 0.1
RASTER_CAP = 1.5
RASTER_CORRIDOR = 6.0
# ---- obstacle outcome: Go1 trunk collision box (Isaac Lab UNITREE_GO1_CFG / unitree go1.urdf: 0.3762 x 0.0935 x 0.114)
TRUNK_HALF = (0.1881, 0.04675, 0.057)
TRUNK_INFLATE = 0.03         # m added to every half extent
# ---- people (A)
PERSON_C = 1.0               # m: centre-to-centre lateral separation a person keeps from the robot when it yields
PERSON_AHEAD_SIDE = 2.5      # m: walker starts stepping aside when the robot is this far ahead in its lane
PERSON_AHEAD_HALT = 1.5      # m: walker stops walking forward while the robot is this close ahead in its lane
STAND_AHEAD = 3.0            # m: a standing person steps aside when it is this far ahead in the robot's lane
SIDE_SPEED = 0.6             # m/s lateral speed of a yielding person
RETURN_SPEED = 0.3           # m/s lateral speed back to the walking line once the robot has passed
PERSON_NEED = 0.30           # m: clearance a person needs from rigid obstacles at body heights (forest2: 0.25 + 0.05)
CROSS_GAP = (2.0, 4.0)       # m: crosser reaches the centreline when the robot at V would be this far before the line
ONCOMING_GAP = (4.0, 6.0)    # m: oncoming walker starts when the robot at V would be this far before its start point


def fpr_path():
    import sys
    if FPR_CODE not in sys.path:
        sys.path.insert(0, FPR_CODE)
