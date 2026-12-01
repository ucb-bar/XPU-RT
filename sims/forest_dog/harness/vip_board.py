"""Board-in-the-loop perception and planning for the ViPlanner arms: the networks run on a VENTUNO Q (QCS8275, HTP v75)
through one persistent `vqserve` session; pre- and post-processing stay on the host, unchanged from vip_perc.py,
vip_model.py and vip_safety.py, so only the network execution moves to the board.

  BoardClient(cmd)            spawns `cmd` (an ssh command running vqserve on the board), reads its model table
  BoardClipSeg(client, ...)   = vip_perc.ClipSegMulti   (graph: pixel_values -> logits of every prompt)
  BoardDAV2(client, ...)      = vip_perc.DAV2           (graph: img -> predicted_depth)
  BoardVIP(vip, client)       = vip_model.VIP.plan      (graph: masked depth, sem, goal -> keypoints, fear)
  BoardDetector(client, ...)  = vip_safety.Detector     (graph: letterboxed image -> DFL box / class logits;
                                                          ultralytics decode + NMS on the host)

Tensors cross the link as fp16. Every call records the board's graphExecute time (`exec_ms`) and its start / end on
the board's clock, and the host round trip (`rtt_ms`, which includes the SSH tunnel and is logged only). `take_ms()`
returns and clears the per-image board milliseconds accumulated since the last call.

Concurrency: `BoardClient.run_group` sends several requests at once; vqserve runs each model on its own thread, so
graphs of different models execute at the same time on the board. The per-model classes split into `request(rgb1)`
(the graph inputs) and a result cache: the caller runs the group, `put()`s each model's outputs, and the usual
`__call__` then post-processes the cached outputs instead of calling the board again.
"""
import shlex, struct, subprocess, time

import numpy as np
import torch
import torch.nn.functional as F

import vip_perc as VP
from vip_sem import CID

MAGIC = 0x32525156


class BoardClient:
    def __init__(self, cmd, log=print):
        self.p = subprocess.Popen(cmd if isinstance(cmd, list) else shlex.split(cmd), stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, bufsize=0)
        self.models = {}
        while True:
            line = self.p.stdout.readline().decode()
            if not line:
                raise RuntimeError("vqserve exited before READY (see its stderr)")
            if line.startswith("READY"):
                break
            if line.startswith("MODEL"):
                tok = line.split(); k, name = int(tok[1]), tok[2]
                ni = int(tok[4]); ins = [self._t(x) for x in tok[5:5 + ni]]
                no = int(tok[6 + ni]); outs = [self._t(x) for x in tok[7 + ni:7 + ni + no]]
                self.models[name] = (k, ins, outs)
                log(f"[board] model {name}: in {ins} out {outs}")
        self.n = 0; self.rtt = 0.0; self.exec = 0.0; self.rid = 0; self.groups = 0
        self.ping_ms = np.median([self.ping() for _ in range(5)])
        log(f"[board] ready, link ping {self.ping_ms:.1f} ms")

    @staticmethod
    def _t(s):
        n, d = s.rsplit(":", 1)
        return n, tuple(int(v) for v in d.split("x"))

    def _read(self, n):
        b = bytearray()
        while len(b) < n:
            c = self.p.stdout.read(n - len(b))
            if not c:
                raise RuntimeError("vqserve closed the connection")
            b += c
        return bytes(b)

    def ping(self):
        t0 = time.perf_counter(); self.p.stdin.write(struct.pack("<IIII", MAGIC, 0, 0xFFFFFFFF, 1)); self._read(32)
        return 1e3 * (time.perf_counter() - t0)

    def _send(self, rid, name, arrs, last):
        k, ins, outs = self.models[name]
        assert len(arrs) == len(ins), (name, len(arrs))
        buf = [struct.pack("<IIII", MAGIC, rid, k, 1 if last else 0)]
        for a, (nm, sh) in zip(arrs, ins):
            a = a.detach().float().cpu().numpy() if torch.is_tensor(a) else np.asarray(a, np.float32)
            assert a.size == int(np.prod(sh)), (name, nm, a.shape, sh)
            buf.append(np.ascontiguousarray(a, np.float16).tobytes())
        self.p.stdin.write(b"".join(buf))

    def run_group(self, reqs):
        """reqs: [(name, [inputs])]. One group: vqserve holds them until the last has arrived, then runs all at once.
        Returns [(outputs, exec_ms, t_start_ms, t_end_ms)] in request order (board CLOCK_MONOTONIC times)."""
        t0 = time.perf_counter(); ids = {}
        for r, (name, arrs) in enumerate(reqs):
            self.rid += 1; ids[self.rid] = (r, name); self._send(self.rid, name, arrs, r == len(reqs) - 1)
        res = [None] * len(reqs)
        for _ in reqs:
            magic, rid, status, ex, ts, te = struct.unpack("<IIIfdd", self._read(32))
            r, name = ids[rid]
            if magic != MAGIC or status != 0:
                raise RuntimeError(f"vqserve {name}: status {status}")
            outs = [np.frombuffer(self._read(2 * int(np.prod(sh))), np.float16).astype(np.float32).reshape(sh)
                    for _, sh in self.models[name][2]]
            res[r] = (outs, float(ex), ts, te); self.exec += ex
        self.n += len(reqs); self.rtt += 1e3 * (time.perf_counter() - t0); self.groups += 1
        return res

    def run(self, name, *arrs):
        """one request: ([fp32 numpy outputs], exec_ms, rtt_ms)"""
        t0 = time.perf_counter(); (outs, ex, _, _), = self.run_group([(name, list(arrs))])
        return outs, ex, 1e3 * (time.perf_counter() - t0)

    def close(self):
        try:
            self.p.stdin.close(); self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


class _Timed:
    def _init_ms(self): self._ms = []; self._cache = []
    def take_ms(self):
        m, self._ms = self._ms, []
        return m
    def put(self, outs, ex):
        """outputs of one image computed in a concurrent group (consumed in order by the next __call__ / detect)"""
        self._cache.append((outs, ex))
    def _get(self, *arrs):
        if self._cache:
            outs, ex = self._cache.pop(0)
        else:
            outs, ex, _ = self.c.run(self.name, *arrs)
        self._ms.append(ex)
        return outs


class BoardClipSeg(_Timed):
    """vip_perc.ClipSegMulti with the network on the board (graph `name`: (1,3,352,352) -> (1,K,352,352))."""
    def __init__(self, client, prompts="p3", name="clip", dev="cuda:0"):
        P = VP.PROMPTS[prompts] if isinstance(prompts, str) else prompts
        self.c, self.name, self.dev, self.size = client, name, dev, 352
        self.cls = torch.tensor([CID[c] for _, c in P], device=dev)
        self.mean, self.std = VP.CLIP_MEAN.to(dev), VP.CLIP_STD.to(dev)
        assert client.models[name][2][0][1][1] == len(P), "board CLIPSeg prompt count differs from the arm's prompt set"
        self._init_ms()

    @torch.no_grad()
    def request(self, rgb1):
        x = F.interpolate(VP._f(rgb1), size=(self.size, self.size), mode="bicubic", align_corners=False).clamp(0, 1)
        return self.name, [(x - self.mean) / self.std]

    @torch.no_grad()
    def __call__(self, rgb):
        H, W = rgb.shape[1:3]
        out = []
        for j in range(rgb.shape[0]):
            lg, = self._get(*(self.request(rgb[j:j + 1])[1] if not self._cache else []))
            lg = F.interpolate(torch.from_numpy(lg).to(self.dev), size=(H, W), mode="bilinear", align_corners=False)
            out.append(self.cls[lg.argmax(1)].to(torch.uint8))
        return torch.cat(out, 0)


class BoardDAV2(_Timed):
    """vip_perc.DAV2 with the network on the board (graph `name`: (1,3,h,w) -> (1,h,w) predicted depth)."""
    def __init__(self, client, hw=(252, 448), name="da2", dev="cuda:0"):
        self.c, self.name, self.dev, self.hw = client, name, dev, tuple(hw)
        assert client.models[name][1][0][1][2:] == self.hw, "board DA-V2 input size differs from the arm's dhw"
        self.mean, self.std = VP.IMN_MEAN.to(dev), VP.IMN_STD.to(dev)
        self._init_ms()

    @torch.no_grad()
    def request(self, rgb1):
        x = F.interpolate(VP._f(rgb1), size=self.hw, mode="bicubic", align_corners=False).clamp(0, 1)
        return self.name, [(x - self.mean) / self.std]

    @torch.no_grad()
    def __call__(self, rgb):
        H, W = rgb.shape[1:3]
        out = []
        for j in range(rgb.shape[0]):
            d, = self._get(*(self.request(rgb[j:j + 1])[1] if not self._cache else []))
            d = torch.from_numpy(d).to(self.dev).view(1, 1, *self.hw)
            out.append(F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)[:, 0])
        return torch.cat(out, 0)


class BoardVIP(_Timed):
    """vip_model.VIP.plan with the network on the board. The depth mask of vip_model.Net (non-finite or > max_depth
    -> 0) runs here, on the host: the HTP has no quantized IsInf. The graph is the DualAutoEncoder on (d, sem, goal)."""
    def __init__(self, vip, client, name="vipl"):
        self.v, self.c, self.name = vip, client, name
        self._init_ms()

    @torch.no_grad()
    def plan(self, depth, sem, goal):
        d, s = self.v.prep(depth.to(self.v.dev), sem.to(self.v.dev))
        d = torch.where(torch.isfinite(d) & (d <= self.v.max_depth), d, torch.zeros_like(d))
        kps, fears = [], []
        for j in range(d.shape[0]):
            kp, fear = self._get(d[j:j + 1], s[j:j + 1], goal[j:j + 1].float())
            kps.append(kp); fears.append(fear)
        kp = torch.from_numpy(np.concatenate(kps, 0)).to(self.v.dev); fear = torch.from_numpy(np.concatenate(fears, 0)).to(self.v.dev)
        path = self.v.traj.TrajGeneratorFromPFreeRot(kp, step=0.1)
        return kp, path, fear


class BoardDetector(_Timed):
    """vip_safety.Detector with YOLOv8n on the board. The predictor's letterbox (auto, stride 32: 360x640 -> 192x320)
    and BGR->RGB / 255 run here; the board graph stops before the Detect decode, which runs here with ultralytics' own
    head (_inference), NMS and box rescale. `prefetch` lets the caller run detection now and hand the boxes to a
    deferred Gate.observe."""
    def __init__(self, client, weights, imgsz=320, name="yolo"):
        from ultralytics import YOLO
        from ultralytics.data.augment import LetterBox
        self.c, self.name, self.imgsz = client, name, int(imgsz)
        self.lb = LetterBox((self.imgsz, self.imgsz), auto=True, stride=32)
        self.lb_hw = tuple(client.models[name][1][0][1][2:])
        self.head = YOLO(weights).model.float().eval().fuse().model[-1]; self.head.training = False
        self.feats = [torch.zeros(1, 1, self.lb_hw[0] // int(s), self.lb_hw[1] // int(s)) for s in self.head.stride]
        self.prefetched = None
        self._init_ms()

    def request(self, rgb1):
        lb = self.lb(image=np.ascontiguousarray(rgb1[0].cpu().numpy()[..., ::-1]))
        assert lb.shape[:2] == self.lb_hw, (lb.shape, self.lb_hw)
        return self.name, [np.ascontiguousarray(lb[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255.0]

    @torch.no_grad()
    def detect(self, rgb_u8, conf):
        from ultralytics.utils import nms, ops
        out = []
        for j, im in enumerate(rgb_u8.cpu().numpy()):
            b, s = self._get(*(self.request(rgb_u8[j:j + 1])[1] if not self._cache else []))
            y = self.head._inference(dict(boxes=torch.from_numpy(b).view(1, 64, -1), scores=torch.from_numpy(s).view(1, 80, -1), feats=self.feats))
            d = nms.non_max_suppression(y, conf, 0.7, classes=[0], max_det=300)[0]
            if len(d):
                d[:, :4] = ops.scale_boxes(self.lb_hw, d[:, :4], im.shape[:2])
                out.append(np.concatenate([d[:, :4].numpy(), d[:, 4:5].numpy()], 1))
            else:
                out.append(np.zeros((0, 5)))
        return out

    def __call__(self, rgb_u8, conf):
        if self.prefetched is not None:
            o, self.prefetched = self.prefetched, None
            return o
        return self.detect(rgb_u8, conf)
