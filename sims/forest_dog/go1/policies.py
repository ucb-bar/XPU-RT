"""Simulator-independent policies for the Go1 fusion study (pure torch; used in mjlab/MuJoCo Warp and in Isaac).

Conventions (MuJoCo joint order FR, FL, RR, RL x hip, thigh, calf):
  prop (N, 42) = gyro 3, projected gravity 3, joint pos - default 12, joint vel 12, last action 12   [mjlab actor order]
  command (N, 2) = (vx, yaw rate);  skill = one of SKILLS
  teacher input (47 / 45) = prop, (vx, 0, wz), [sin, cos of the gait clock]
  student observation (45) = gyro 3, gravity 3, goal (vx, wz, skill code) 3, joint pos 12, joint vel 12, last action 12
  action (12): target = default + ACTION_SCALE * a
"""
import math, os, sys, types, importlib.util
import torch

JOINTS = [f"{leg}_{j}_joint" for leg in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf")]
DEFAULT_Q = [0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8]
# mjlab go1_constants: rotor inertia 0.000111842, gear 6 (hip, thigh) / 9 (calf), 10 Hz natural frequency, damping ratio 2
_ARM_H, _ARM_K = 0.000111842 * 36, 0.000111842 * 81
_W = 10 * 2.0 * 3.1415926535
KP = [_ARM_H * _W ** 2, _ARM_H * _W ** 2, _ARM_K * _W ** 2] * 4
KD = [4 * _ARM_H * _W, 4 * _ARM_H * _W, 4 * _ARM_K * _W] * 4
ARMATURE = [_ARM_H, _ARM_H, _ARM_K] * 4
EFFORT = [23.7, 23.7, 35.55] * 4
ACTION_SCALE = [0.25 * e / k for e, k in zip(EFFORT, KP)]
JOINT_RANGE = [(-0.863, 0.863), (-0.686, 4.501), (-2.818, -0.888)] * 4

SKILLS = {
    "stand": dict(code=0.0, vx=(0.0, 0.0), wz=(0.0, 0.0), gait=None),
    "walk": dict(code=1.0, vx=(0.0, 0.6), wz=(-0.5, 0.5), gait="walk"),
    "trot": dict(code=2.0, vx=(0.3, 1.5), wz=(-0.4, 0.4), gait="trot"),
    "curve": dict(code=2.0, vx=(0.3, 1.0), wz=(-1.2, 1.2), gait="trot"),
    "turn": dict(code=2.0, vx=(-0.1, 0.3), wz=(-1.5, 1.5), gait="trot"),
}
GAITS = {"trot": dict(freq=2.5, duty=0.55, off=(0.0, 0.5, 0.5, 0.0)), "walk": dict(freq=1.5, duty=0.75, off=(0.5, 0.0, 0.25, 0.75))}
# evaluation grids (vx, wz) per skill
GRIDS = {
    "stand": [(0.0, 0.0)],
    "walk": [(v, w) for v in (0.1, 0.3, 0.5) for w in (-0.4, 0.0, 0.4)],
    "trot": [(v, w) for v in (0.4, 0.8, 1.2) for w in (-0.4, 0.0, 0.4)],
    "curve": [(v, w) for v in (0.4, 0.8) for w in (-1.0, -0.6, 0.6, 1.0)],
    "turn": [(0.0, w) for w in (-1.2, -0.6, 0.6, 1.2)] + [(0.2, -1.2), (0.2, 1.2)],
}


class Teacher:
    """rsl_rl 5.x actor checkpoint (obs normaliser + ELU MLP) as a deterministic policy."""
    def __init__(self, ckpt, skill, device="cpu"):
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
        self.skill, self.gait = skill, SKILLS[skill]["gait"]
        self.mean, self.std = sd["obs_normalizer._mean"].to(device), sd["obs_normalizer._std"].to(device)
        ks = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
        self.W = [(sd[f"mlp.{i}.weight"].to(device), sd[f"mlp.{i}.bias"].to(device)) for i in ks]
        self.n_in = self.W[0][0].shape[1]
        assert self.n_in == 42 + 3 + (2 if self.gait else 0), (self.n_in, skill)
        self.params = sum(w.numel() + b.numel() for w, b in self.W)
        self.macs = sum(w.numel() for w, b in self.W)

    def obs(self, prop, cmd, t):
        """prop (N, 42), cmd (N, 2), t (N,) seconds since this skill became active."""
        x = [prop, cmd[:, :1], torch.zeros_like(cmd[:, :1]), cmd[:, 1:2]]
        if self.gait:
            ph = 2 * math.pi * ((t * GAITS[self.gait]["freq"]) % 1.0)
            x += [torch.sin(ph)[:, None], torch.cos(ph)[:, None]]
        return torch.cat(x, -1)

    @torch.no_grad()
    def act(self, prop, cmd, t):
        x = (self.obs(prop, cmd, t) - self.mean) / (self.std + 1e-2)
        for i, (w, b) in enumerate(self.W):
            x = x @ w.T + b
            if i < len(self.W) - 1:
                x = torch.nn.functional.elu(x)
        return x


def student_obs(prop, cmd, code):
    """(N, 42), (N, 2), (N,) -> (N, 45) with the goal (vx, wz, skill code) in slots 6:9."""
    return torch.cat([prop[:, :6], cmd, code[:, None], prop[:, 6:]], -1)


def _load_model_cls(repo):
    base = os.path.join(repo, "diffusion_policy", "diffusion_policy")
    def imp(name, rel):
        spec = importlib.util.spec_from_file_location(name, os.path.join(base, rel)); m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m; spec.loader.exec_module(m); return m
    for pkg in ("diffusion_policy", "diffusion_policy.model", "diffusion_policy.model.diffusion", "diffusion_policy.model.common"):
        sys.modules.setdefault(pkg, types.ModuleType(pkg))
    imp("diffusion_policy.model.diffusion.positional_embedding", "model/diffusion/positional_embedding.py")
    imp("diffusion_policy.model.common.module_attr_mixin", "model/common/module_attr_mixin.py")
    return imp("diffusion_policy.model.diffusion.transformer_for_diffusion", "model/diffusion/transformer_for_diffusion.py").TransformerForDiffusion


def _betas_cos(n, max_beta=0.999):
    f = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    return torch.tensor([min(1 - f((i + 1) / n) / f(i / n), max_beta) for i in range(n)], dtype=torch.float32)


class DDPM:
    """diffusers 0.27 DDPMScheduler.step re-implemented (epsilon prediction, fixed_small variance, clip_sample 1.0,
    squaredcos_cap_v2 betas, 'trailing' timesteps, prev_t = t - T_train // n as diffusers); checked equal to diffusers by
    check_ddpm.py. Lets the student run where diffusers 0.27 cannot be installed (the Isaac env)."""
    def __init__(self, num_train_timesteps=10, beta_schedule="squaredcos_cap_v2", clip_sample=True, prediction_type="epsilon",
                 variance_type="fixed_small", **kw):
        assert beta_schedule == "squaredcos_cap_v2" and prediction_type == "epsilon" and variance_type == "fixed_small", (beta_schedule, prediction_type, variance_type)
        self.Tn = int(num_train_timesteps); self.clip = bool(clip_sample)
        self.ac = torch.cumprod(1.0 - _betas_cos(self.Tn), 0)

    def timesteps(self, n):
        import numpy as np
        return (np.round(np.arange(self.Tn, 0, -self.Tn / n)).astype(np.int64) - 1).tolist()      # diffusers 'trailing'

    def step(self, eps, t, x, n, gen):
        pt = t - self.Tn // n
        a_t = float(self.ac[t]); a_p = float(self.ac[pt]) if pt >= 0 else 1.0
        b_t, b_p = 1 - a_t, 1 - a_p; ca = a_t / a_p; cb = 1 - ca
        x0 = (x - b_t ** 0.5 * eps) / a_t ** 0.5
        if self.clip: x0 = x0.clamp(-1.0, 1.0)
        mean = (a_p ** 0.5 * cb / b_t) * x0 + (ca ** 0.5 * b_p / b_t) * x
        if t > 0:
            var = max(b_p / b_t * cb, 1e-20)
            mean = mean + var ** 0.5 * torch.randn(eps.shape, generator=gen, device=eps.device, dtype=eps.dtype)
        return mean


def export_student(ckpt, out, ema=True):
    """release-workspace checkpoint (dill + OmegaConf) -> plain torch file (no dill / omegaconf / diffusers needed to load)."""
    import dill
    from omegaconf import OmegaConf
    p = torch.load(open(ckpt, "rb"), pickle_module=dill, map_location="cpu", weights_only=False)
    c = OmegaConf.to_container(p["cfg"].policy, resolve=True)
    sd = p["state_dicts"]["ema_model" if ema else "model"]
    torch.save(dict(policy_cfg=c, state_dict=dict(sd), source=os.path.abspath(ckpt), ema=ema), out)


class Student:
    """Diffusion policy trained here with the DiffuseLoco method (NOT the released DiffuseLoco model).

    Loads a checkpoint written by the release's workspace; runs the release's unmodified denoiser file with DDPM
    (a re-implementation of diffusers' DDPMScheduler.step, checked equal). Control scheme of the release: observations t-8..t-1 in, action index 8 of 16 out, every tick.
    idx / obs_lag select the variants of the delay study:
      obs_lag=1, idx=8  the release's scheme (delayed inputs)
      obs_lag=0, idx=7  no input delay
      idx=9, 10         chunk-compensated extra delay (the caller applies the action 1 or 2 ticks late)
    """
    def __init__(self, ckpt, repo, device="cpu", ema=True, seed=0, n_steps=None):
        if ckpt.endswith(".pt"):          # exported (export_student): plain torch file
            p = torch.load(ckpt, map_location="cpu", weights_only=False); c = p["policy_cfg"]; sd = p["state_dict"]
        else:
            import dill
            from omegaconf import OmegaConf
            p = torch.load(open(ckpt, "rb"), pickle_module=dill, map_location="cpu", weights_only=False)
            c = OmegaConf.to_container(p["cfg"].policy, resolve=True); sd = p["state_dicts"]["ema_model" if ema else "model"]
        m = dict(c["model"]); m.pop("_target_")
        self.model = _load_model_cls(repo)(**m)
        self.model.load_state_dict({k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}, strict=True)
        self.model.eval().to(device)
        n = "normalizer.params_dict."
        self.o_scale, self.o_off = sd[n + "obs.scale"].to(device), sd[n + "obs.offset"].to(device)
        self.a_scale, self.a_off = sd[n + "action.scale"].to(device), sd[n + "action.offset"].to(device)
        s = dict(c["noise_scheduler"]); s.pop("_target_"); self.sched = DDPM(**s)   # 'trailing' timesteps: = the release's 9..0 at 10 steps
        self.n_steps = int(n_steps or c["num_inference_steps"]); self.To, self.T, self.Da = int(c["n_obs_steps"]), int(c["horizon"]), int(c["action_dim"])
        self.device = device; self.gen = torch.Generator(device=device).manual_seed(seed)
        self.params = sum(q.numel() for q in self.model.parameters())
        self.hist = None

    @torch.no_grad()
    def predict(self, obs_hist):
        cond = obs_hist.to(self.device) * self.o_scale + self.o_off
        x = torch.randn((cond.shape[0], self.T, self.Da), device=self.device, generator=self.gen)
        for t in self.sched.timesteps(self.n_steps):
            x = self.sched.step(self.model(x, torch.tensor(t, device=self.device), cond), t, x, self.n_steps, self.gen)
        return (x - self.a_off) / self.a_scale

    def reset(self, ids, o):
        """(re)start the history of envs `ids` with observation o (len(ids), 45)."""
        if self.hist is None:
            self.hist = o[:, None, :].repeat(1, self.To + 1, 1).clone()
        else:
            self.hist[ids] = o[:, None, :].repeat(1, self.To + 1, 1)

    @torch.no_grad()
    def board_record(self, o, n_steps=5, obs_lag=1, goal_now=True):
        """The K3 loco job's input (ModelBlaster ddpm model, XPU-RT runtime/walker serve): advances the history exactly
        as act() does and returns (N, To*45 + T*Da*(1 + n_steps)) float32 = normalised cond window, initial noise x and
        one noise block per denoising step (zero for t = 0), drawn from self.gen in policies.DDPM's order."""
        if self.hist is None: self.reset(None, o)
        else:
            self.hist = torch.roll(self.hist, -1, 1); self.hist[:, -1] = o
        h = self.hist[:, :-1] if obs_lag == 1 else self.hist[:, 1:]
        if goal_now:
            h = h.clone(); h[:, :, 6:9] = o[:, None, 6:9]
        cond = h.to(self.device) * self.o_scale + self.o_off
        N = cond.shape[0]
        x = torch.randn((N, self.T, self.Da), device=self.device, generator=self.gen)
        nz = [torch.randn((N, self.T, self.Da), device=self.device, generator=self.gen) if t > 0
              else torch.zeros((N, self.T, self.Da), device=self.device) for t in self.sched.timesteps(n_steps)]
        return torch.cat([cond.reshape(N, -1), x.reshape(N, -1)] + [z.reshape(N, -1) for z in nz], 1).float()

    def board_action(self, x, idx=8):
        """the K3 loco job's output x (T, Da) normalised -> the action at chunk index idx (Da,)"""
        x = torch.as_tensor(x, device=self.device).view(self.T, self.Da)
        return ((x - self.a_off) / self.a_scale)[idx]

    def act(self, o, idx=8, obs_lag=1, goal_now=True):
        """o (N, 45): newest observation. Returns the action at chunk index idx (N, 12)."""
        if self.hist is None: self.reset(None, o)
        else:
            self.hist = torch.roll(self.hist, -1, 1); self.hist[:, -1] = o
        h = self.hist[:, :-1] if obs_lag == 1 else self.hist[:, 1:]
        if goal_now:                      # as the release's runner: the current goal overwrites the goal slots of the history
            h = h.clone(); h[:, :, 6:9] = o[:, None, 6:9]
        return self.predict(h)[:, idx]
