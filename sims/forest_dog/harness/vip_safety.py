"""YOLO person safety layer for the ViPlanner arms (XPU-RT forest_dog).

The chained stack is
    RGB -> Depth Anything V2 (metric, ground-plane scaled) + CLIPSeg (semantics) -> ViPlanner -> path follower -> (vx, wz)
    RGB -> YOLOv8n persons, ranged with the arm's depth image                       -> safety gate on vx
    (vx, wz) -> Go1 diffusion locomotion policy (DiffuseLoco method) -> joint PD

The gate does not touch ViPlanner's inputs: ViPlanner still plans from depth + semantics alone. YOLO only limits the
forward speed the follower asks for, as a separate safety layer:

    r = range of the nearest detected person whose centre is inside the corridor |y| <= corridor_m ahead of the camera
    factor = 0                                  r <= halt_m      (halt: vx = 0; wz is left to the planner)
             (r - halt_m) / (slow_m - halt_m)   halt_m < r < slow_m
             1                                  otherwise or no person
    vx <- factor * vx

A detection stays in force for hold_s after the frame it came from (the detector runs at the planner rate, 10 Hz).
The halt keeps the planner's yaw rate: on training trail 10001 a halt that also zeroed wz deadlocked (a person who had
stepped aside stayed in the corridor, and the robot could not turn away; 105 s halted, timeout at progress 0.38).
corridor_m = 0.45 m is the Go1 trunk half-width plus a margin.
halt_m = 1.5 m is forest_ground_v2's own yield distance (people halt within 1.5 m ahead of the robot).

Arm key (all optional):
    "safety": {"det": "yolov8n@320", "conf": 0.25, "halt_m": 1.5, "slow_m": 3.0, "corridor_m": 0.45, "hold_s": 0.5,
               "q": 0.25}
q is the depth quantile taken inside the box's central region (lower quantile = nearer surface; robust to background
pixels around the person).
"""
import os
import time

import numpy as np
import torch

DEFAULTS = dict(det="yolov8n@320", conf=0.25, halt_m=1.5, slow_m=3.0, corridor_m=0.45, hold_s=0.5, q=0.25)
PERSON = 0  # COCO class id


class Detector:
    """One YOLO model shared by every arm that names the same det string."""

    def __init__(self, det, device):
        from ultralytics import YOLO
        wts, sz = det.split("@")
        if wts == "yolov8n":
            wts = os.environ.get("YOLO_WEIGHTS", "yolov8n.pt")
        elif not os.path.exists(wts):      # forest-dyn-aware: other sizes next to YOLO_WEIGHTS (or in YOLO_DIR)
            ydir = os.environ.get("YOLO_DIR") or os.path.dirname(os.environ.get("YOLO_WEIGHTS", "") or ".")
            if os.path.exists(os.path.join(ydir, wts + ".pt")):
                wts = os.path.join(ydir, wts + ".pt")
        self.model, self.imgsz, self.device = YOLO(wts), int(sz), device

    def __call__(self, rgb_u8, conf):
        """rgb_u8: (B, H, W, 3) uint8 tensor. Returns per image an (n, 5) array [x0, y0, x1, y1, conf] of persons."""
        if getattr(self, "prefetched", None) is not None:      # netfid schedule walk: boxes detected at the YOLO job's start
            out, self.prefetched = self.prefetched, None
            return out
        imgs = rgb_u8.cpu().numpy()
        # Called exactly as the forest harness calls its YOLO (BGR views, no device argument): passing device= makes
        # ultralytics' select_device rewrite CUDA_VISIBLE_DEVICES inside the running Isaac Sim process.
        res = self.model.predict([im[..., ::-1] for im in imgs], imgsz=self.imgsz, classes=[PERSON], verbose=False, conf=conf)
        out = []
        for r in res:
            b = r.boxes
            out.append(np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]], 1) if len(b) else np.zeros((0, 5)))
        return out


def person_ranges(boxes, depth, K, q=0.25):
    """Range (forward x, lateral y, both m, camera world convention: x forward, y left) of each box from a z-depth image.
    Depth is sampled in the central 50 % x 60 % of the box; invalid (<= 0 or non-finite) pixels are ignored."""
    H, W = depth.shape
    fx, cx = float(K[0, 0]), float(K[0, 2])
    out = []
    for x0, y0, x1, y1, _ in boxes:
        bw, bh = x1 - x0, y1 - y0
        u0, u1 = int(max(0, x0 + 0.25 * bw)), int(min(W, x1 - 0.25 * bw + 1))
        v0, v1 = int(max(0, y0 + 0.2 * bh)), int(min(H, y1 - 0.2 * bh + 1))
        patch = depth[v0:v1, u0:u1]
        patch = patch[np.isfinite(patch) & (patch > 0.05)]
        if patch.size == 0:
            continue
        x = float(np.quantile(patch, q))
        y = -(0.5 * (x0 + x1) - cx) / fx * x
        out.append((x, y))
    return out


class Gate:
    def __init__(self, idx, specs, device):
        self.spec = {i: dict(DEFAULTS, **specs[i]) for i in idx}
        self.idx = list(idx)
        self.dets = {}
        for i in idx:
            d = self.spec[i]["det"]
            if d not in self.dets:
                self.dets[d] = Detector(d, device)
        self._halted = {}
        self.r = {i: np.inf for i in idx}      # nearest in-corridor person range in force
        self.t_r = {i: -1e9 for i in idx}      # time of the frame it came from
        self.log = {i: dict(spec=self.spec[i], frames=0, frames_person=0, frames_corridor=0, min_r=None, halt_s=0.0,
                            slow_s=0.0, ms=0.0, events=[]) for i in idx}

    def observe(self, t, envs, rgb_u8, depth, K):
        """envs: env ids of this frame batch (subset of idx); rgb_u8 (B, H, W, 3); depth (B, H, W) tensor, metres."""
        by_det = {}
        for j, i in enumerate(envs):
            by_det.setdefault((self.spec[i]["det"], self.spec[i]["conf"]), []).append(j)
        dn = depth.float().cpu().numpy()
        for (d, conf), jj in by_det.items():
            t0 = time.perf_counter()
            boxes = self.dets[d](rgb_u8[jj], conf)
            ms = 1e3 * (time.perf_counter() - t0) / len(jj)
            for b, j in zip(boxes, jj):
                i = envs[j]; s = self.spec[i]; L = self.log[i]
                L["frames"] += 1; L["ms"] += ms
                rr = person_ranges(b, dn[j], K, s["q"])
                if len(b):
                    L["frames_person"] += 1
                inside = [x for x, y in rr if abs(y) <= s["corridor_m"]]
                if inside:
                    L["frames_corridor"] += 1
                    r = min(inside)
                    self.r[i], self.t_r[i] = r, t
                    L["min_r"] = r if L["min_r"] is None else min(L["min_r"], r)
                    if len(L["events"]) < 2000:
                        L["events"].append((round(t, 2), round(r, 2), len(b)))
                elif t - self.t_r[i] > s["hold_s"]:
                    self.r[i] = np.inf

    def factor(self, i, t):
        s = self.spec[i]
        if t - self.t_r[i] > s["hold_s"]:
            self.r[i] = np.inf
        r = self.r[i]
        if r <= s["halt_m"]:
            return 0.0
        if r < s["slow_m"]:
            return (r - s["halt_m"]) / (s["slow_m"] - s["halt_m"])
        return 1.0

    def apply(self, i, t, dt, vx, wz):
        f = self.factor(i, t)
        if f <= 0.0:
            self.log[i]["halt_s"] += dt
            if not self._halted.get(i, False):      # forest-dynamic: count safety stops (halt onsets) and their times
                self.log[i]["halts"] = self.log[i].get("halts", 0) + 1
                if len(self.log[i].setdefault("halt_t", [])) < 200: self.log[i]["halt_t"].append(round(t, 2))
            self._halted[i] = True
            return 0.0, wz
        self._halted[i] = False
        if f < 1.0:
            self.log[i]["slow_s"] += dt
        return f * vx, wz

    def summary(self, i):
        L = dict(self.log[i])
        L["ms"] = L["ms"] / max(1, L["frames"])
        L["halt_s"] = round(L["halt_s"], 2); L["slow_s"] = round(L["slow_s"], 2)
        return L
