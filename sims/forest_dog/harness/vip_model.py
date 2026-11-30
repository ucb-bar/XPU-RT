"""ViPlanner (leggedrobotics/viplanner @6fcf3c6, BSD-3) inference wrapper: the release's own network, config loader and
trajectory generator are imported unmodified from third_party/viplanner.

  VIP(model_dir, device).plan(depth (n,1,H,W) metres, sem (n,3,H,W) uint8-valued 0..255 RGB in the ViPlanner colour
      space, goal_cam (n,3) in the camera's world-convention frame: x forward, y left, z up)
      -> keypoints (n,5,3), path (n,51,3) camera frame, fear (n,1)
Pre-processing as the release's Isaac Lab VIPlannerAlgo.plan_dual: resize to img_input_size (360x640, torchvision
Resize, antialias None), depth > max_depth (15 m) and non-finite -> 0, semantic / 255.
"""
import os, sys
import torch
import torchvision.transforms as T

VIP_ROOT = os.environ.get("VIP_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "viplanner"))
if VIP_ROOT not in sys.path:
    sys.path.insert(0, VIP_ROOT)
import types, yaml                                           # noqa: E402
# viplanner/config (learning_cfg, costmap_cfg) uses dataclass defaults that fail on Python >= 3.11; inference needs
# only the network and trajectory files, so the config package is stubbed and model.yaml is read with a plain loader
# (python/object tags -> dicts). Release files are not modified.
_vp = os.path.join(VIP_ROOT, "viplanner")
for _n, _d in (("viplanner", _vp), ("viplanner.config", os.path.join(_vp, "config"))):
    if _n not in sys.modules:
        _m = types.ModuleType(_n); _m.__path__ = [_d]; sys.modules[_n] = _m
sys.modules["viplanner.config"].TrainCfg = object


class _L(yaml.SafeLoader):
    pass
_L.add_multi_constructor("tag:yaml.org,2002:python/object", lambda l, s_, n: l.construct_mapping(n, deep=True))


def load_cfg(path):
    c = yaml.load(open(path), Loader=_L)["config"]
    return types.SimpleNamespace(**c)
from viplanner.plannernet import DualAutoEncoder            # noqa: E402
from viplanner.traj_cost_opt.traj_opt import TrajOpt         # noqa: E402


class Net(torch.nn.Module):
    """pre-processing + network in one module (what is exported to ONNX): inputs at the network resolution."""
    def __init__(self, ae, max_depth):
        super().__init__(); self.ae = ae; self.max_depth = float(max_depth)

    def forward(self, depth, sem, goal):
        d = torch.where(torch.isfinite(depth) & (depth <= self.max_depth), depth, torch.zeros_like(depth))
        return self.ae(d, sem / 255.0, goal)


class VIP:
    def __init__(self, model_dir, device="cuda"):
        self.cfg = load_cfg(os.path.join(model_dir, "model.yaml"))
        dc = self.cfg.data_cfg[0] if isinstance(self.cfg.data_cfg, list) else self.cfg.data_cfg
        self.max_depth, self.max_goal = float(dc["max_depth"]), float(dc["max_goal_distance"])
        assert self.cfg.sem and not self.cfg.rgb
        ae = DualAutoEncoder(self.cfg)
        try:
            sd, _ = torch.load(os.path.join(model_dir, "model.pt"), weights_only=True, map_location="cpu")
        except ValueError:
            sd = torch.load(os.path.join(model_dir, "model.pt"), weights_only=True, map_location="cpu")
        ae.load_state_dict(sd)
        self.net = Net(ae, self.max_depth).eval().to(device)
        self.dev = device
        self.hw = tuple(self.cfg.img_input_size)
        self.rs = T.Resize(self.hw, antialias=None)
        self.traj = TrajOpt()
        self.params = sum(p.numel() for p in ae.parameters())

    def prep(self, depth, sem):
        """depth (n,1,H,W) float metres, sem (n,3,H,W) float 0..255 -> network-resolution tensors."""
        return self.rs(depth.float()), self.rs(sem.float())

    @torch.no_grad()
    def plan(self, depth, sem, goal):
        d, s = self.prep(depth.to(self.dev), sem.to(self.dev))
        kp, fear = self.net(d, s, goal.to(self.dev).float())
        path = self.traj.TrajGeneratorFromPFreeRot(kp, step=0.1)
        return kp, path, fear
