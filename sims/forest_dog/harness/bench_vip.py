"""Node measurements for the ViPlanner stacks (batch 1): params, MACs per call (torch FlopCounterMode: FLOPs / 2 over
conv / matmul / attention ops), latency median / p95 on one CPU core (FP32, torch.set_num_threads(1), run under
taskset -c <core>) and on the GPU (FP32 and FP16 where used in closed loop), method as diffloco_steer bench_nodes.py.
  python bench_vip.py --model DIR --out bench.json [--gpu 1] [--n 50]
"""
import argparse, json, os, sys, time
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

import vip_model as VM
import vip_perc as VP
import vip_sem as VS
import vip_follow as VF

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--gpu", type=int, default=1); ap.add_argument("--cpu", type=int, default=1)
ap.add_argument("--n", type=int, default=30); ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--prompts", default="p1")
a = ap.parse_args()
torch.set_num_threads(a.threads)
R = dict(host=os.uname().nodename, threads=a.threads, torch=torch.__version__,
         cpu=[l.split(":")[1].strip() for l in open("/proc/cpuinfo") if "model name" in l][0],
         gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, nodes={})


def lat(fn, n=a.n, warm=5, sync=False):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        if sync: torch.cuda.synchronize()
        t0 = time.perf_counter(); fn()
        if sync: torch.cuda.synchronize()
        ts.append(1e3 * (time.perf_counter() - t0))
    return dict(median_ms=float(np.median(ts)), p95_ms=float(np.percentile(ts, 95)), n=n)


def macs(fn):
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() / 2


img = torch.tensor((np.random.rand(1, 360, 640, 3) * 255).astype(np.uint8))
H, W = 360, 640
for dev in (["cpu"] if a.cpu else []) + (["cuda:0"] if a.gpu and torch.cuda.is_available() else []):
    sync = dev != "cpu"
    key = "cpu" if dev == "cpu" else "gpu"
    # ViPlanner
    vip = VM.VIP(a.model, dev)
    d = torch.full((1, 1, H, W), 5.0, device=dev); s = torch.zeros(1, 3, H, W, device=dev); g = torch.tensor([[5.0, 0, 0]], device=dev)
    nd = R["nodes"].setdefault("viplanner", dict(params=vip.params, input="depth 1x360x640 + semantic RGB 3x360x640 + goal 3", output="5 keypoints (camera frame) + fear; spline -> 51 points"))
    if "macs" not in nd:
        nd["macs"] = macs(lambda: vip.net(d, s, g))
        nd["macs_depth_encoder"] = macs(lambda: vip.net.ae.encoder_depth(d.expand(-1, 3, -1, -1)))
    with torch.no_grad():
        nd[key + "_fp32"] = lat(lambda: vip.plan(d, s, g), sync=sync)
        if sync:
            nh = vip.net.half()
            nd[key + "_fp16"] = lat(lambda: nh(d.half(), s.half(), g.half()), sync=True)
            vip.net.float()
    # CLIPSeg multi-prompt
    cs = VP.ClipSegMulti(dev, a.prompts)
    x = img.to(dev)
    nd = R["nodes"].setdefault("clipseg_multi", dict(params=sum(p.numel() for p in cs.m.clip.vision_model.parameters()) + sum(p.numel() for p in cs.m.decoder.parameters()),
                                                      prompts=len(cs.prompts), input="RGB 352x352 (resized from 640x360)", output=f"{len(cs.prompts)} prompt logit maps -> ViPlanner class map"))
    if "macs" not in nd:
        nd["macs"] = macs(lambda: cs.logits(x))
        nd["macs_image_encoder"] = macs(lambda: cs.m.clip.vision_model(pixel_values=torch.zeros(1, 3, 352, 352, device=dev), output_hidden_states=True))
        nd["macs_decoder_per_prompt"] = (nd["macs"] - nd["macs_image_encoder"]) / len(cs.prompts)
    nd[key + "_fp32"] = lat(lambda: cs(x), sync=sync)
    # SegFormer-B0 Cityscapes (candidate)
    try:
        sf = VP.SegformerCS(dev)
        nd = R["nodes"].setdefault("segformer_b0_cs", dict(params=sum(p.numel() for p in sf.m.parameters()), input="RGB 512x1024", output="19 Cityscapes logits -> ViPlanner class map"))
        if "macs" not in nd:
            nd["macs"] = macs(lambda: sf(x))
        nd[key + "_fp32"] = lat(lambda: sf(x), sync=sync)
    except Exception as e:
        R["nodes"]["segformer_b0_cs"] = dict(error=repr(e))
    # DA-V2 metric outdoor small
    for hw in ((252, 448), (280, 378)):
        da = VP.DAV2(dev, hw=hw, half=False)
        nm = f"dav2_metric_s_{hw[0]}x{hw[1]}"
        nd = R["nodes"].setdefault(nm, dict(params=sum(p.numel() for p in da.m.parameters()), input=f"RGB {hw[0]}x{hw[1]}", output="metric depth -> 360x640"))
        if "macs" not in nd:
            nd["macs"] = macs(lambda: da(x))
        nd[key + "_fp32"] = lat(lambda: da(x), sync=sync)
        if sync:
            dh = VP.DAV2(dev, hw=hw, half=True)
            nd[key + "_fp16"] = lat(lambda: dh(x), sync=True)
# path follower + semantic colouring (CPU only)
F = VF.Follower(1, maxSpeed=0.8)
path = np.stack([np.linspace(0, 5, 51), 0.2 * np.linspace(0, 5, 51) ** 1.2, np.zeros(51)], 1)
R["nodes"]["path_follower"] = dict(params=0, macs="~400 flops (51-point transform + sort)", cpu=lat(lambda: F.compute(0, path, np.zeros(3), np.array([1.0, 0, 0, 0]), 0.02), n=500))
cidx = np.random.randint(0, len(VS.NAMES), (H, W)).astype(np.uint8)
R["nodes"]["semantic_colourise"] = dict(params=0, cpu=lat(lambda: VS.colorize(cidx), n=100))
json.dump(R, open(a.out, "w"), indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items()} for k, v in R["nodes"].items()}, indent=1)[:6000])
