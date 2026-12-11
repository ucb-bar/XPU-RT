"""Light perception rungs for the ViPlanner arms (closed-loop check of the vq-light-percep ladder).

Host-side fp32 versions of the networks the light-perception study built for the VENTUNO Q NPU (ModelBlaster branch
vq-light-percep: models/clipseg_lr.py, models/light_percep.py; host code vq_light_percep/code/percep.py). Each rung is
a Depth Anything V2 input size, a CLIPSeg input size and prompt set, or geometric semantics in place of CLIPSeg:

  rung  depth (DA-V2 input)  semantics                 NPU ms / frame (DA-V2 + seg + ViPlanner + YOLOv8n)
  R0    252 x 448            CLIPSeg @352, p5           56.1
  R1    252 x 448            CLIPSeg @224, p4           38.6
  R2    252 x 448            CLIPSeg @160, p4           33.6
  R3    210 x 378            CLIPSeg @160, p4           27.2
  R5    154 x 266            CLIPSeg @160, p4           21.3
  G1    252 x 448            geometric (seg-free)       25.1

p5 = "a dirt path", "forest floor", "a tree", "a person", "the sky" (the p3 set of vip_perc.py, same order);
p4 = p5 without "a person" (persons are left to the YOLO safety layer). Weights come from the HF hub cache (HF_HOME).

Arm keys (inside "vip"):
  sem       "clipseg_lr" (this module's CLIPSeg) | "geo" (seg-free, from the arm's own scaled depth)
  seg_size  CLIPSeg input size (multiple of 16)
  prompts   "p5" | "p4"
  depth     "dav2_fp32" (this module's DA-V2, fp32; vip_perc.DAV2 runs fp16)
  dhw       DA-V2 input [H, W] (multiples of 14)
  npu_ms    modelled latency: the plan reaches the path follower this many ms (sim time) after frame capture
  yolo_ms   modelled latency of the YOLO safety observation (default 0.565: YOLOv8n first on the NPU)
"""
import numpy as np
import torch
import torch.nn.functional as F

from vip_sem import CID

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
IMN_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMN_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
P5 = [("a dirt path", "sidewalk"), ("forest floor", "terrain"), ("a tree", "vegetation"), ("a person", "person"),
      ("the sky", "sky")]
PROMPTS = {"p5": P5, "p4": [p for p in P5 if p[0] != "a person"]}
_SHARED = {}


def _f(x):
    return x.permute(0, 3, 1, 2).float() / 255.0


def _clipseg(dev):
    if ("clip", dev) not in _SHARED:
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
        rid = "CIDAS/clipseg-rd64-refined"
        _SHARED[("clip", dev)] = (CLIPSegForImageSegmentation.from_pretrained(rid).to(dev).eval(), CLIPSegProcessor.from_pretrained(rid))
    return _SHARED[("clip", dev)]


def _dav2(dev):
    if ("dav2", dev) not in _SHARED:
        from transformers import AutoModelForDepthEstimation
        rid = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
        _SHARED[("dav2", dev)] = AutoModelForDepthEstimation.from_pretrained(rid).to(dev).eval()
    return _SHARED[("dav2", dev)]


class ClipSegLR:
    """CIDAS/clipseg-rd64-refined at input size S with a prompt set; HF interpolates the 224-trained position
    embeddings to S / 16 patches per side (as percep.ClipSeg). Per pixel argmax over the kept prompts."""

    def __init__(self, dev="cuda:0", size=352, prompts="p5"):
        self.m, proc = _clipseg(dev)
        P = PROMPTS[prompts]
        t = proc(text=[p for p, _ in P], return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            self.cond = self.m.get_conditional_embeddings(batch_size=len(P), input_ids=t["input_ids"],
                                                          attention_mask=t["attention_mask"])
        self.cls = torch.tensor([CID[c] for _, c in P], device=dev)
        self.size, self.dev = int(size), dev
        self.mean, self.std = CLIP_MEAN.to(dev), CLIP_STD.to(dev)

    @torch.no_grad()
    def logits(self, rgb):
        x = F.interpolate(_f(rgb), size=(self.size, self.size), mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.mean) / self.std
        vo = self.m.clip.vision_model(pixel_values=x, output_hidden_states=True)
        acts = [vo.hidden_states[i + 1] for i in self.m.extract_layers]
        n, K = x.shape[0], self.cond.shape[0]
        acts = [a.repeat_interleave(K, 0) for a in acts]
        lg = self.m.decoder(acts, self.cond.repeat(n, 1)).logits
        s = lg.shape[-1]
        return lg.view(n, K, s, s)

    @torch.no_grad()
    def __call__(self, rgb):
        H, W = rgb.shape[1:3]
        lg = F.interpolate(self.logits(rgb), size=(H, W), mode="bilinear", align_corners=False)
        return self.cls[lg.argmax(1)].to(torch.uint8)


class DAV2F:
    """depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf in fp32 at input hw (multiples of 14); z-depth at the
    camera resolution (scaled per frame by the harness's ground_scale)."""

    def __init__(self, dev="cuda:0", hw=(252, 448)):
        self.m = _dav2(dev)
        self.hw, self.dev = tuple(int(v) for v in hw), dev
        self.mean, self.std = IMN_MEAN.to(dev), IMN_STD.to(dev)

    @torch.no_grad()
    def __call__(self, rgb):
        H, W = rgb.shape[1:3]
        x = F.interpolate(_f(rgb), size=self.hw, mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.mean) / self.std
        d = self.m(pixel_values=x).predicted_depth.float()
        return F.interpolate(d[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]


def geo_sem(z, K, R, h):
    """Seg-free semantics from metric z-depth (percep.geo_sem, the EVAL-X3 geometric proxy): points within 0.25 m of
    the ground plane or below it -> terrain; other returns -> vegetation; no return (0 or > 15 m) with the ray above
    the horizon -> sky, below -> terrain. z (H, W) numpy, K 3x3, R camera world-convention frame -> world, h camera
    height above the ground. Returns (H, W) uint8 class index."""
    H, W = z.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    ray = np.stack([np.ones_like(u), -(u - K[0, 2]) / K[0, 0], -(v - K[1, 2]) / K[1, 1]], -1)
    up = ray @ R[2].astype(np.float32)
    pz = z * up
    out = np.full((H, W), CID["vegetation"], np.uint8)
    out[np.abs(pz + h) < 0.25] = CID["terrain"]
    out[pz < -h] = CID["terrain"]
    nr = (z <= 0) | (z > 15.0)
    out[nr & (up > 0)] = CID["sky"]
    out[nr & (up <= 0)] = CID["terrain"]
    return out
