"""Ground-truth semantic image in ViPlanner's class / colour space for forest_ground_v2 (PREDECLARE section 2).

Mapping (scene class -> ViPlanner class, colour from viplanner/config/viplanner_sem_meta.py):
  Trail / Spur ribbons                         -> sidewalk   [0, 255, 0]     (traversable, intended; loss 0)
  Terrain mesh, Outer plane                    -> terrain    [255, 255, 0]   (traversable, not intended; loss 1)
  soft objects (forest_ground_v2 fg2.classes:  -> terrain    [255, 255, 0]
    ferns, saplings < 0.6 m, grasses, litter)
  rigid objects (tree, shrub, log, stump,      -> vegetation [153, 0, 153]   (obstacle; loss 2) -- the release's COCO
    rock, roots, saplings >= 0.6 m)                                             mapping also puts rock and tree in vegetation
  people                                       -> person     [255, 0, 0]     (obstacle)
  no geometry (sky dome)                       -> sky        [102, 0, 51]    (obstacle colour = background)
  anything else labelled by nobody             -> static     [0, 0, 0]       (the release's Isaac rule for UNLABELLED)
Labels use the semantic type "vip" (UsdSemantics LabelsAPI on the object Xform, inherited by the instanced asset);
the camera's semantic_filter is "vip:*", so labels shipped inside the assets are ignored.
"""
import numpy as np
import torch

COLORS = {"sidewalk": (0, 255, 0), "terrain": (255, 255, 0), "vegetation": (153, 0, 153), "person": (255, 0, 0),
          "sky": (102, 0, 51), "static": (0, 0, 0)}
NAMES = list(COLORS)
CID = {n: i for i, n in enumerate(NAMES)}
PALETTE = np.array([COLORS[n] for n in NAMES], np.uint8)


def label_scene(stage, lay, n_envs, n_people):
    from isaacsim.core.utils.semantics import add_labels
    from fg2.classes import obj_class
    cnt = {}
    def lab(path, name):
        pr = stage.GetPrimAtPath(path)
        if pr.IsValid():
            add_labels(pr, [name], instance_name="vip"); cnt[name] = cnt.get(name, 0) + 1
        return pr.IsValid()
    cls = ["vegetation" if obj_class(o["kind"], o["id"], o["scale"]) == "rigid" else "terrain" for o in lay["objects"]]
    for e in range(n_envs):
        r = f"/World/envs/env_{e}/Forest"
        lab(f"{r}/Terrain", "terrain"); lab(f"{r}/Outer", "terrain")
        lab(f"{r}/Trail", "sidewalk"); lab(f"{r}/Spur", "sidewalk")
        for i, o in enumerate(lay["objects"]):
            lab(f"{r}/Objects/{o['kind']}_{i:05d}", cls[i])
        for j in range(n_people):
            lab(f"/World/envs/env_{e}/person_{j:02d}", "person")
    return cnt


def class_image(cam, env_ids):
    """(n, H, W) uint8 ViPlanner class index (into NAMES) from the camera's semantic_segmentation output
    (colorize off: int ids + per-env idToLabels)."""
    seg = cam.data.output["semantic_segmentation"]
    seg = seg[..., 0] if seg.dim() == 4 else seg
    out = []
    for e in env_ids:
        info = cam.data.info[e]["semantic_segmentation"]["idToLabels"]
        lut = np.full(max([int(k) for k in info] + [0]) + 1, CID["static"], np.uint8)
        for k, v in info.items():
            name = None
            if isinstance(v, dict):
                name = v.get("vip") or next(iter(v.values()), None)
            elif isinstance(v, str):
                name = v
            if name in ("BACKGROUND",):
                lut[int(k)] = CID["sky"]
            elif name in CID:
                lut[int(k)] = CID[name]
        s = seg[e].to(torch.int64).cpu().numpy()
        out.append(lut[np.clip(s, 0, len(lut) - 1)])
    return np.stack(out)


def colorize(cidx):
    """(n, H, W) class index -> (n, H, W, 3) uint8 ViPlanner colours."""
    return PALETTE[cidx]
