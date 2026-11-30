"""Perception networks for the ViPlanner tracks (weights from the HF hub cache, HF_HOME).

ClipSegMulti   CIDAS/clipseg-rd64-refined at 352x352: one CLIP ViT-B/16 image pass, the FiLM decoder once per prompt
               (text embeddings precomputed); per pixel argmax of the prompt logits -> ViPlanner class index.
SegformerCS    nvidia/segformer-b0-finetuned-cityscapes-1024-1024 (candidate for track A; Cityscapes classes map 1:1 onto
               ViPlanner's), run at 512x1024 -> ViPlanner class index.
DAV2           depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf, input H x W (multiples of 14), output metric
               z-depth (m) at the camera resolution.
All take uint8 RGB (n, H, W, 3) torch on the GPU and return torch on the GPU.
"""
import torch
import torch.nn.functional as F

from vip_sem import CID

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
IMN_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMN_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# prompt sets: list of (prompt, ViPlanner class); chosen on training-trail frames (PREDECLARE section 3)
PROMPTS = {
    "p1": [("a dirt path", "sidewalk"), ("grass", "terrain"), ("the ground", "terrain"), ("a tree", "vegetation"),
           ("a bush", "vegetation"), ("a rock", "vegetation"), ("a fallen log", "vegetation"), ("a person", "person"),
           ("the sky", "sky")],
    "p2": [("a dirt path", "sidewalk"), ("grass", "terrain"), ("ferns", "terrain"), ("leaf litter on the forest floor", "terrain"),
           ("a tree trunk", "vegetation"), ("a bush", "vegetation"), ("a rock", "vegetation"), ("a fallen log", "vegetation"),
           ("a person", "person"), ("the sky", "sky")],
    "p3": [("a dirt path", "sidewalk"), ("forest floor", "terrain"), ("a tree", "vegetation"), ("a person", "person"),
           ("the sky", "sky")],
}


def _f(x):
    return x.permute(0, 3, 1, 2).float() / 255.0


class ClipSegMulti:
    def __init__(self, dev="cuda:0", prompts="p1", half=False):
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
        rid = "CIDAS/clipseg-rd64-refined"
        self.m = CLIPSegForImageSegmentation.from_pretrained(rid).to(dev).eval()
        proc = CLIPSegProcessor.from_pretrained(rid)
        P = PROMPTS[prompts] if isinstance(prompts, str) else prompts
        self.prompts = P
        t = proc(text=[p for p, _ in P], return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            self.cond = self.m.get_conditional_embeddings(batch_size=len(P), input_ids=t["input_ids"],
                                                          attention_mask=t["attention_mask"])     # (K, 512)
        self.cls = torch.tensor([CID[c] for _, c in P], device=dev)
        self.dev = dev; self.size = 352
        self.mean, self.std = CLIP_MEAN.to(dev), CLIP_STD.to(dev)

    @torch.no_grad()
    def logits(self, rgb):
        x = F.interpolate(_f(rgb), size=(self.size, self.size), mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.mean) / self.std
        vo = self.m.clip.vision_model(pixel_values=x, output_hidden_states=True)
        acts = [vo.hidden_states[i + 1] for i in self.m.extract_layers]
        n, K = x.shape[0], self.cond.shape[0]
        acts = [a.repeat_interleave(K, 0) for a in acts]
        lg = self.m.decoder(acts, self.cond.repeat(n, 1)).logits      # (n*K, 352, 352)
        return lg.view(n, K, self.size, self.size)

    @torch.no_grad()
    def __call__(self, rgb):
        H, W = rgb.shape[1:3]
        lg = F.interpolate(self.logits(rgb), size=(H, W), mode="bilinear", align_corners=False)
        return self.cls[lg.argmax(1)].to(torch.uint8)


CS2VIP = {"road": "sidewalk", "sidewalk": "sidewalk", "building": "static", "wall": "static", "fence": "static",
          "pole": "static", "traffic light": "static", "traffic sign": "static", "vegetation": "vegetation",
          "terrain": "terrain", "sky": "sky", "person": "person", "rider": "person", "car": "static", "truck": "static",
          "bus": "static", "train": "static", "motorcycle": "static", "bicycle": "static"}


class SegformerCS:
    def __init__(self, dev="cuda:0", road_as="sidewalk"):
        from transformers import SegformerForSemanticSegmentation
        rid = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
        self.m = SegformerForSemanticSegmentation.from_pretrained(rid).to(dev).eval()
        lab = self.m.config.id2label
        m = dict(CS2VIP); m["road"] = road_as
        self.cls = torch.tensor([CID[m[lab[i]]] for i in range(len(lab))], device=dev)
        self.dev = dev; self.hw = (512, 1024)
        self.mean, self.std = IMN_MEAN.to(dev), IMN_STD.to(dev)

    @torch.no_grad()
    def __call__(self, rgb):
        H, W = rgb.shape[1:3]
        x = (F.interpolate(_f(rgb), size=self.hw, mode="bilinear", align_corners=False) - self.mean) / self.std
        lg = F.interpolate(self.m(pixel_values=x).logits, size=(H, W), mode="bilinear", align_corners=False)
        return self.cls[lg.argmax(1)].to(torch.uint8)


class DAV2:
    def __init__(self, dev="cuda:0", hw=(252, 448), half=True):
        from transformers import AutoModelForDepthEstimation
        rid = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
        self.m = AutoModelForDepthEstimation.from_pretrained(rid).to(dev).eval()
        self.half = half
        if half:
            self.m = self.m.half()
        self.dev = dev; self.hw = tuple(hw)
        self.mean, self.std = IMN_MEAN.to(dev), IMN_STD.to(dev)

    @torch.no_grad()
    def __call__(self, rgb):
        H, W = rgb.shape[1:3]
        x = F.interpolate(_f(rgb), size=self.hw, mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.mean) / self.std
        d = self.m(pixel_values=x.half() if self.half else x).predicted_depth.float()
        return F.interpolate(d[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]


def ground_scale(z, K, R, h_cam, row_frac=0.3, stride=4):
    """Honest per-frame scale for a monocular depth map from the camera's known height above the ground under the robot
    (leg kinematics; here the trunk height above the terrain + the mount): pixels in the bottom row_frac of the image
    whose back-projected point lies > 0.05 m below the camera are taken as ground near the robot; each implies the scale
    h_cam / (-dz); the median is returned (clipped 0.05-20; 1.0 if < 20 pixels qualify).
    z (H, W) predicted z-depth, K 3x3, R (3, 3) camera world-convention frame -> world."""
    import numpy as np
    H, W = z.shape
    v0 = int(H * (1 - row_frac))
    vv, uu = np.mgrid[v0:H:stride, 0:W:stride]
    d = z[vv, uu].astype(np.float64)
    pc = np.stack([d, -(uu - K[0, 2]) / K[0, 0] * d, -(vv - K[1, 2]) / K[1, 1] * d], -1)
    dz = pc @ R[2]
    ok = np.isfinite(dz) & (dz < -0.05) & np.isfinite(d) & (d > 0)
    if ok.sum() < 20:
        return 1.0
    return float(np.clip(np.median(h_cam / (-dz[ok])), 0.05, 20.0))
