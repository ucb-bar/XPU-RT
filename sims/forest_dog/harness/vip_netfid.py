"""netfid: staged networks for the network-fidelity sweep (host fp32 wrappers in the vip_rungs interface).

  NNDepth   k1-newnets FastDepth / Lite-Mono depth rungs (vip_depth_rungs.NNDepth, snapshot in $NETFID_NETS):
            arm vip keys depth "nn_<net>" (e.g. nn_fastdepth128), dhw [H, W], dckpt <checkpoint>; output metric z-depth
            at camera size; the harness applies its ground scale (dscale "ground"), as in the EVAL-X3 numbers.
  LRASPPSeg k1-lightrung LR-ASPP MobileNetV3 segmenter (seg_net.SegNet, 7 classes, tall_grass -> terrain):
            arm vip keys sem "lraspp", seg_arch small | large, seg_ckpt <checkpoint>, seg_hw [H, W]; bilinear resize of the
            camera frame to seg_hw, argmax, nearest upsample to camera size (as seg_x3.py).
$NETFID_NETS holds the code (nets.py, vip_depth_rungs.py, fastdepth.py, seg_net.py) and checkpoints (fd128.pt,
seg_small.pt), copied from k1_newnets / k1_lightrung on 2026-12-04 (md5 fd128 83f200b5, seg_small 0f106d8f)."""
import os
import sys

import torch
import torch.nn.functional as F

NETS = os.environ.get("NETFID_NETS", "/scratch2/dima/netfid_sweep/nets")
os.environ.setdefault("NN_ASSETS", NETS)
if NETS not in sys.path:
    sys.path.insert(0, NETS)


def _ck(p):
    return p if os.path.isabs(p) else os.path.join(NETS, p)


class NNDepth:
    def __init__(self, dev, net, ckpt, hw):
        import nets
        self.m = nets.build(net, init="none", ckpt=_ck(ckpt)).to(dev).eval()
        self.hw, self.dev = tuple(int(v) for v in hw), dev

    @torch.no_grad()
    def __call__(self, rgb):
        x = torch.as_tensor(rgb, device=self.dev)
        H, W = x.shape[1:3]
        x = x.permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=self.hw, mode="bilinear", align_corners=False, antialias=True).clamp(0, 1)
        d = self.m.depth(self.m(self.m.prep(x)).float())
        return F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)[:, 0]


class LRASPPSeg:
    def __init__(self, dev, arch, ckpt, hw):
        import seg_net as S
        self.m = S.SegNet(arch, pretrained=False).to(dev).eval()
        self.m.load_state_dict(torch.load(_ck(ckpt), map_location="cpu"))
        self.lut = torch.tensor(S.TO_VIP, device=dev)
        self.hw, self.dev = tuple(int(v) for v in hw), dev

    @torch.no_grad()
    def __call__(self, rgb):
        x = torch.as_tensor(rgb, device=self.dev)
        H, W = x.shape[1:3]
        x = F.interpolate(x.permute(0, 3, 1, 2).float() / 255.0, size=self.hw, mode="bilinear", align_corners=False)
        c = self.m(x).argmax(1)
        c = F.interpolate(c[:, None].float(), size=(H, W), mode="nearest")[:, 0].long()
        return self.lut[c].to(torch.uint8)
