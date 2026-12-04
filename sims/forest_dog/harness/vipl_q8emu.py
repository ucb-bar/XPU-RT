"""vipl_q8emu.py (q8-sim, 2026-12-04): exact GPU emulator of the static W8A8 ViPlanner plans (the K1 / VENTUNO "q8" board
numerics) as a drop-in ViPlanner backend for closed-loop sims.

The reference is ModelBlaster harness_hexagon/q8/q8_model.py Q8Model.run (bit-identical to the VENTUNO board and to the K1
plan interpreter on EVAL-X3). This module re-implements that integer model in torch with the same arithmetic:
  * encoders: uint8 NHWC activations held as int8 (x - 128); every conv is an im2col int8 x int8 -> int32 GEMM
    (torch._int_mm on CUDA; exact: |acc| < 2^31 for every layer), the 128 offset is added back exactly
    (acc = W.(x - 128) + 128 sum(W)); epilogues (acc + ib) >> sh, uint8 clamp / int16 wrap, identity residual
    (x R + 2^(q-1)) >> q, block output clamp((sat16(vm + vs) + 16) >> 5) in int32, as the simulator's int64 (no value
    leaves int32 range).
  * input quantize, decoder dequantize / requantize and the fc chain in binary32 elementwise ops, one IEEE op per kernel
    (no FMA contraction), in the simulator's order; 16-bit decoder tensors as (hi, lo) uint8 planes through the same
    int8 GEMMs; the goal term G is computed per lane on the CPU in numpy with the simulator's expression.
  * fear sigmoid: the simulator's numpy binary32 expression on the CPU (see sigmoid below).
Parameters come from one npz exported from Q8Model (q8_sim/code/export_q8_params.py; plan md5s in its meta).

  emu = Q8Emu(npz, device)            emu.run(d, s, g) -> kp (n, 5, 3) f32, fear (n, 1) f32 on device
      d (n, 1, 360, 640) f32 metres after the release's depth cleanup (> max_depth / non-finite -> 0)
      s (n, 3, Hs, Ws) f32 semantic image / 255 at the plan's semantic size (360 x 640 full, 180 x 320 lite)
      g (n, >= 3) f32 goal in the camera frame
  Q8VIP(vip, npz) / Q8LiteVIP(vip, npz, shw): .plan(depth, sem, goal) as vip_model.VIP.plan / vip_light.LiteVIP.plan.
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

f32 = np.float32
LAYERS = [(1, 64, 1), (2, 128, 2), (3, 256, 2), (4, 512, 2)]
ENC = ("d", "s")
KV = 5


def _class_map():
    ry = np.array([0] + [1] * 8 + [2]); rx = np.array([0] + [1] * 16 + [2])
    return (ry[:, None] * 3 + rx[None, :]).reshape(-1)              # [180] border class of each 10 x 18 output pixel


class _GEMM:
    """int8 GEMM with exact int32 result: A (M, K) int8 x W (N, K) int8 -> (M, N) int32."""

    def __init__(self, Wq, dev, impl):
        N, K = Wq.shape
        self.N, self.K = N, K
        self.Kp, self.Np = (K + 7) // 8 * 8, (N + 7) // 8 * 8
        W = np.zeros((self.Np, self.Kp), np.int8); W[:N, :K] = Wq
        self.impl = impl
        if impl == "int":
            self.Wt = torch.from_numpy(W.T.copy()).to(dev)              # (Kp, Np) int8
        else:
            self.Wt = torch.from_numpy(W.T.astype(np.float64)).to(dev)
        self.wsum128 = torch.from_numpy(128 * Wq.astype(np.int64).sum(1).astype(np.int32)).to(dev)   # [N]

    def __call__(self, A, shifted=True):
        """A (M, K) int8; shifted: A holds x - 128 (adds 128 sum(W) back)"""
        M = A.shape[0]
        if self.Kp != self.K:
            A = F.pad(A, (0, self.Kp - self.K))
        if self.impl == "int":
            Mp = max(M, 32)
            if Mp != M:
                A = F.pad(A, (0, 0, 0, Mp - M))
            acc = torch._int_mm(A.contiguous(), self.Wt)[:M, :self.N]
        else:
            acc = (A.double() @ self.Wt)[:, :self.N].round().to(torch.int32)    # exact: integer sums < 2^53
        return acc + self.wsum128 if shifted else acc


class Q8Emu:
    def __init__(self, npz, device="cuda", impl="auto"):
        z = np.load(npz)
        self.meta = json.loads(str(z["meta"]))
        self.dev = torch.device(device)
        if impl == "auto":
            impl = "int" if self.dev.type == "cuda" and hasattr(torch, "_int_mm") else "f64"
        self.impl = impl
        T = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), device=self.dev, dtype=dt)
        self.inv = {e: T(z[f"inv/{e}.in"].astype(f32)) for e in ENC}
        self.cv = {}
        for k in z.files:
            if k.startswith("conv/") and k.endswith("/Wq"):
                nm = k[5:-3]
                N, C, KH, KW, st, pd, mode = (int(v) for v in z[f"conv/{nm}/geom"])
                self.cv[nm] = dict(g=_GEMM(z[k].astype(np.int64), self.dev, impl), C=C, KH=KH, KW=KW, st=st, pd=pd, mode=mode,
                                   sh=T(z[f"conv/{nm}/sh"]), ib=T(z[f"conv/{nm}/ib"]))
        self.ident = {k[6:]: tuple(int(v) for v in z[k]) for k in z.files if k.startswith("ident/")}
        self.c1 = _GEMM(z["dc1/Wq"].astype(np.int64), self.dev, impl)
        self.c1_sA = T(z["dc1/sA"]); self.c1_inv = T(z["dc1/inv"])
        self.c1_A, self.c1_B = z["dc1/A"].astype(f32), z["dc1/B"].astype(f32)          # numpy (goal term on the CPU)
        self.cmap = _class_map()
        self.c2 = _GEMM(z["dc2/Wq"].astype(np.int64), self.dev, impl)
        self.c2_sA, self.c2_b, self.c2_inv = T(z["dc2/sA"]), T(z["dc2/b"]), T(z["dc2/inv"])
        self.fc = {}
        for nm in ("fc1", "fc2", "fc3", "frc1", "frc2"):
            self.fc[nm] = dict(g=_GEMM(z[f"fc/{nm}/Wq"].astype(np.int64), self.dev, impl), sA=T(z[f"fc/{nm}/sA"]),
                               b=T(z[f"fc/{nm}/b"]), inv=T(z[f"fc/{nm}/inv"]) if f"fc/{nm}/inv" in z.files else None)
        self.sem_hw = tuple(self.meta["sem_hw"])
        self.n_neg_in = 0                                                                 # inputs below 0 clamped (see q_input)

    # ---------------------------------------------------------------- pieces
    def q_input(self, x, e):
        """q = min(255, trunc(fl(fl(x * inv) + 0.5))) in binary32 -> int8 (q - 128), NHWC. The simulator assumes x >= 0
        (depth, semantic image); a negative input is clamped to 0 here (the uint8 input kernel's range) and counted."""
        t = x.float() * self.inv[e]
        t = t + 0.5
        q = torch.clamp(torch.trunc(t), max=255.0)
        neg = q < 0
        if bool(neg.any()):
            self.n_neg_in += int(neg.sum()); q = torch.clamp(q, min=0.0)
        return (q.to(torch.int32) - 128).to(torch.int8).permute(0, 2, 3, 1).contiguous()

    @staticmethod
    def im2col(x, KH, KW, st, pd, padval):
        """x (n, H, W, C) int8 -> (n * OH * OW, KH * KW * C) in (kh, kw, c) order"""
        if pd:
            x = F.pad(x.permute(0, 3, 1, 2), (pd, pd, pd, pd), value=padval).permute(0, 2, 3, 1)
        x = x.contiguous()
        n, Hp, Wp, C = x.shape
        OH, OW = (Hp - KH) // st + 1, (Wp - KW) // st + 1
        v = x.as_strided((n, OH, OW, KH, KW, C), (Hp * Wp * C, st * Wp * C, st * C, Wp * C, C, 1))
        return v.reshape(n * OH * OW, KH * KW * C), (n, OH, OW)

    def conv(self, nm, x8):
        """x8 (n, H, W, C) int8 holding u - 128 -> int32 (n, OH, OW, N): u8 mode clamp((acc + ib) >> sh, 0, 255),
        v16 mode wrap16((acc + ib) >> sh)"""
        c = self.cv[nm]
        A, (n, OH, OW) = self.im2col(x8, c["KH"], c["KW"], c["st"], c["pd"], -128)
        acc = c["g"](A)
        v = torch.bitwise_right_shift(acc + c["ib"], c["sh"])
        if c["mode"] == 0:
            v = torch.clamp(v, 0, 255)
        else:
            v = ((v + 32768) & 65535) - 32768
        return v.view(n, OH, OW, -1)

    @staticmethod
    def to8(u):
        return (u - 128).to(torch.int8)

    def encoder(self, e, x):
        q = self.q_input(x, e)
        u = self.conv(f"{e}.stem", q)                                                     # int32 0..255
        p = F.max_pool2d(u.permute(0, 3, 1, 2).to(torch.float32), 3, 2, 1)              # exact on integers, -inf pad
        q = self.to8(p.to(torch.int32).permute(0, 2, 3, 1).contiguous())
        for li, _, _ in LAYERS:
            for bi in (0, 1):
                yn = f"{e}.l{li}.{bi}.y"
                h = self.to8(self.conv(f"{e}.l{li}.{bi}.h", q))
                if yn in self.ident:
                    R, qq = self.ident[yn]
                    vs = torch.clamp(((q.to(torch.int32) + 128) * R + (1 << (qq - 1))) >> qq, -32768, 32767)
                else:
                    vs = self.conv(yn + ".ds", q)
                vm = self.conv(yn, h)
                u = torch.clamp((torch.clamp(vm + vs, -32768, 32767) + (1 << (KV - 1))) >> KV, 0, 255)
                q = self.to8(u)
        return q                                                                          # (n, h, w, 512) int8

    @staticmethod
    def requant16(y, inv):
        y = torch.clamp(y, min=0.0)
        t = y * inv
        t = t + 0.5
        return torch.clamp(torch.trunc(t), max=65535.0).to(torch.int32)

    @staticmethod
    def y16(ah, al, sA, b):
        t = ah.to(torch.float32) * 256.0
        t = t + al.to(torch.float32)
        t = t * sA
        return t + b

    def goal_term(self, g):
        """G (n, 180, 512) f32: the simulator's per-border-class goal bias, computed in numpy per lane"""
        out = []
        for gi in g:
            gi = gi.astype(f32)
            G = (self.c1_B + self.c1_A[:, :, 0] * gi[0]).astype(f32)
            G = (G + (self.c1_A[:, :, 1] * gi[1]).astype(f32)).astype(f32)
            G = (G + (self.c1_A[:, :, 2] * gi[2]).astype(f32)).astype(f32)
            out.append(G[self.cmap])
        return torch.from_numpy(np.stack(out)).to(self.dev)

    def fcrun(self, nm, x16):
        """x16 (n, K) int32 0..65535 -> y (n, N) binary32 [requantized to u16 when the layer has an output scale]"""
        p = self.fc[nm]
        n = x16.shape[0]
        A = torch.cat([x16 >> 8, x16 & 255], 0) - 128
        acc = p["g"](A.to(torch.int8))
        y = self.y16(acc[:n], acc[n:], p["sA"], p["b"])
        return y if p["inv"] is None else self.requant16(y, p["inv"])

    # ---------------------------------------------------------------- forward
    @torch.no_grad()
    def run(self, d, s, g, logits=False):
        n = d.shape[0]
        fd = self.encoder("d", d.to(self.dev))
        fs = self.encoder("s", s.to(self.dev))
        if fs.shape[1:3] != fd.shape[1:3]:                                                # lite: nearest resize (torch rule)
            H, W = fd.shape[1:3]; h, w = fs.shape[1:3]
            iy = torch.arange(H, device=self.dev) * h // H; ix = torch.arange(W, device=self.dev) * w // W
            fs = fs[:, iy][:, :, ix]
        cat = torch.cat([fd, fs], 3)                                                      # (n, 12, 20, 1024)
        A, _ = self.im2col(cat, 5, 5, 1, 1, -128)
        acc = self.c1(A).view(n, 180, 512)
        gn = g.detach().float().cpu().numpy() if torch.is_tensor(g) else np.asarray(g, f32)
        y = acc.to(torch.float32) * self.c1_sA
        y = y + self.goal_term(gn)
        dc1 = self.requant16(y, self.c1_inv).view(n, 10, 18, 512)
        A, _ = self.im2col(self.to8(torch.cat([dc1 >> 8, dc1 & 255], 0)), 3, 3, 1, 0, 0)
        acc = self.c2(A).view(2, n, 128, 256)
        dc2 = self.requant16(self.y16(acc[0], acc[1], self.c2_sA, self.c2_b), self.c2_inv)    # (n, 128, 256)
        f = self.fcrun("fc1", dc2.reshape(n, -1))
        x2 = self.fcrun("fc2", f)
        kp = self.fcrun("fc3", x2)
        r1 = self.fcrun("frc1", f)
        lg = self.fcrun("frc2", r1)
        fear = sigmoid(lg)
        if logits:
            return kp.view(n, 5, 3), fear.view(n, 1), lg
        return kp.view(n, 5, 3), fear.view(n, 1)


def sigmoid(lg):
    """SIGMOID: the simulator's expression f32(1) / (f32(1) + np.exp(-x)) evaluated in numpy on the CPU (n scalars per
    call). numpy's float32 exp is not correctly rounded (it differs from the rounded binary64 exp on ~9 % of float32
    inputs, q8_sim/logs/exptest.log), so the fear value's last bit follows numpy's float32 exp kernel, as the reference."""
    x = lg.detach().float().cpu().numpy().astype(f32)
    fe = (f32(1) / (f32(1) + np.exp(-x))).astype(f32)
    return torch.from_numpy(fe).to(lg.device)


# -------------------------------------------------------------------- ViPlanner backends (drop-ins)
_EMU = {}


def get_emu(npz, device):
    k = (os.path.abspath(npz), str(device))
    if k not in _EMU:
        _EMU[k] = Q8Emu(npz, device)
    return _EMU[k]


def params_path(which, d=None):
    d = d or os.environ.get("VIPL_Q8_DIR", "")
    if not d:
        raise RuntimeError("q8 ViPlanner backend: set VIPL_Q8_DIR (or the runner's --vipl_q8_dir) to the q8-sim params dir")
    return os.path.join(d, {"q8": "vipl_q8_calw_S1.npz", "q8lite": "vipl_q8lite_calw_S1.npz"}[which])


class Q8VIP:
    """vip_model.VIP with the network replaced by the q8 plan emulator (pre-processing and trajectory generator unchanged)."""

    def __init__(self, vip, npz):
        self.v = vip
        self.dev = vip.dev
        self.emu = get_emu(npz, vip.dev)
        assert self.emu.sem_hw == tuple(vip.hw), (self.emu.sem_hw, vip.hw)

    def __getattr__(self, k):                     # everything else (traj, hw, prep, max_depth, ...) from the wrapped VIP
        return getattr(self.v, k)

    @torch.no_grad()
    def plan(self, depth, sem, goal):
        d, s = self.v.prep(depth.to(self.v.dev), sem.to(self.v.dev))
        d = torch.where(torch.isfinite(d) & (d <= self.v.max_depth), d, torch.zeros_like(d))
        kp, fear = self.emu.run(d, s / 255.0, goal.to(self.v.dev).float())
        path = self.v.traj.TrajGeneratorFromPFreeRot(kp, step=0.1)
        return kp, path, fear


class Q8LiteVIP:
    """vip_light.LiteVIP (semantic encoder on a nearest-resized semantic image) through the q8 lite plan emulator."""

    def __init__(self, vip, npz, shw=(180, 320)):
        self.v, self.shw = vip, tuple(int(x) for x in shw)
        self.emu = get_emu(npz, vip.dev)
        assert self.emu.sem_hw == self.shw, ("q8 lite plan is built for", self.emu.sem_hw, "arm asks", self.shw)

    @torch.no_grad()
    def plan(self, depth, sem, goal):
        d, s = self.v.prep(depth.to(self.v.dev), sem.to(self.v.dev))
        d = torch.where(torch.isfinite(d) & (d <= self.v.max_depth), d, torch.zeros_like(d))
        s = F.interpolate(s / 255.0, size=self.shw, mode="nearest")
        kp, fear = self.emu.run(d, s, goal.to(self.v.dev).float())
        path = self.v.traj.TrajGeneratorFromPFreeRot(kp, step=0.1)
        return kp, path, fear
