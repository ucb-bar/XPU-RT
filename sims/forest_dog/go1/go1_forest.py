"""Go1 locomotion node for the forest closed loop (g2cl.py): the navigator's command -> skill -> teacher or diffusion student.

  Loco(rob, N, kinds, delays, teachers, student)   kinds per env: "student" | "teacher" | "kin"
  .step(vx, wz)   call at 50 Hz before the 4 physics steps: reads proprioception (with mjlab's sensor noise), picks the
                  skill from the command (skill_of), runs the policy, applies the action (optionally delayed by `delays`
                  control periods), sets joint targets.
Skill rule (Stage 3 freeze): stand if vx < 0.05 and |wz| < 0.10; turn if vx < 0.30; curve if |wz| > 0.40; else trot.
The student gets goal (vx, wz, code) with code 0 for stand and 2 for the trot family (walk, code 1, is not used here).
kind "fast" (loco-fast, 2026-12-02): a loco-fast DiffuseLoco-method student (blind, obs 45, trained to 3.0 m/s with the
GO-M8010-6 torque-speed envelope); no skill clamp: vx clamped to FAST_VX, wz to FAST_WZ, code 0 / 2 by the stand rule;
ft3 students run the explicit 2-pass DDPM chain ts (1, 0) of the dg5ft3 export (FastStudent).
"""
import math, time, torch
import policies as P
import go1_isaac as G

NAMES = list(P.SKILLS)
FAST_VX, FAST_WZ = (0.0, 3.0), (-1.0, 1.0)


class FastStudent:
    """policies.Student with an explicit DDPM chain (ts) instead of the trailing schedule (ft3: ts = (1, 0))."""
    def __init__(self, ckpt, repo, device="cuda:0", seed=0, ts=(1, 0)):
        self.s = P.Student(ckpt, repo, device=device, seed=seed); self.ts = list(ts) if ts else None
        if self.ts: self.s.predict = self._predict_ts

    @torch.no_grad()
    def _predict_ts(self, obs_hist):
        S = self.s; cond = obs_hist.to(S.device) * S.o_scale + S.o_off; ac = S.sched.ac
        x = torch.randn((cond.shape[0], S.T, S.Da), device=S.device, generator=S.gen)
        for i, t in enumerate(self.ts):
            p = self.ts[i + 1] if i + 1 < len(self.ts) else -1
            eps = S.model(x, torch.tensor(t, device=S.device), cond)
            a_t = float(ac[t]); a_p = float(ac[p]) if p >= 0 else 1.0; b_t, b_p = 1 - a_t, 1 - a_p; ca = a_t / a_p; cb = 1 - ca
            x0 = ((x - b_t ** 0.5 * eps) / a_t ** 0.5).clamp(-1.0, 1.0)
            x = (a_p ** 0.5 * cb / b_t) * x0 + (ca ** 0.5 * b_p / b_t) * x
            if p >= 0: x = x + max(b_p / b_t * cb, 1e-20) ** 0.5 * torch.randn(x.shape, generator=S.gen, device=S.device)
        return (x - S.a_off) / S.a_scale

    def act(self, o):
        return self.s.act(o)


def skill_of(vx, wz):
    s = torch.full_like(vx, NAMES.index("trot"), dtype=torch.long)
    s = torch.where(wz.abs() > 0.40, torch.full_like(s, NAMES.index("curve")), s)
    s = torch.where(vx < 0.30, torch.full_like(s, NAMES.index("turn")), s)
    s = torch.where((vx < 0.05) & (wz.abs() < 0.10), torch.full_like(s, NAMES.index("stand")), s)
    return s


def clamp_cmd(vx, wz, s):
    lo = torch.tensor([P.SKILLS[n]["vx"][0] for n in NAMES], device=vx.device); hi = torch.tensor([P.SKILLS[n]["vx"][1] for n in NAMES], device=vx.device)
    wl = torch.tensor([P.SKILLS[n]["wz"][0] for n in NAMES], device=vx.device); wh = torch.tensor([P.SKILLS[n]["wz"][1] for n in NAMES], device=vx.device)
    return torch.maximum(torch.minimum(vx, hi[s]), lo[s]), torch.maximum(torch.minimum(wz, wh[s]), wl[s])


class Loco:
    def __init__(self, rob, N, kinds, delays, teachers=None, student=None, pdev="cuda:0", seed=0, fast=None, stu_every=None):
        self.rob, self.N, self.pdev = rob, N, pdev
        # netfid-k1t: per-env fast-student rate (denoiser every k control ticks, the case-k1 RateWrap 'chunk' rule: the
        # history keeps its 50 Hz spacing, an off-tick applies the next element of the last predicted chunk, index 8 + age).
        # k = 1 everywhere (default) is the unchanged path.
        self.f_k = torch.tensor(list(stu_every) if stu_every else [1] * N, device=pdev)
        self.f_rate = bool((self.f_k > 1).any()); self.f_chunk = None; self.f_age = torch.zeros(N, dtype=torch.long, device=pdev)
        self.f_preds = torch.zeros(N, dtype=torch.long, device=pdev)
        self.ctl = G.Go1Ctl(rob, N, noise=True, seed=seed)
        self.kind = kinds; self.T = teachers or {}; self.S = student
        self.m_st = torch.tensor([k == "student" for k in kinds], device=pdev)
        self.m_te = torch.tensor([k == "teacher" for k in kinds], device=pdev)
        self.m_fa = torch.tensor([k == "fast" for k in kinds], device=pdev); self.F = fast
        # "board": the student runs on a board (XPU-RT runtime/walker --serve-periodic): step() prepares its input
        # record (bd_rec) and holds the last board action; apply_board() applies a new one when the board finishes it
        self.m_bd = torch.tensor([k == "board" for k in kinds], device=pdev)
        assert not (self.m_bd.any() and self.m_st.any()), "board and GPU student envs share the student's history"
        self.bd_hold = torch.zeros(N, 12, device=pdev); self.bd_rec = None
        self.dl = torch.tensor(list(delays), device=pdev); self.abuf = torch.zeros(N, int(max(delays)) + 1, 12, device=pdev)
        self.code = torch.tensor([P.SKILLS[n]["code"] for n in NAMES], device=pdev)
        self.t_ep = torch.zeros(N, device=pdev); self.lat = []; self.skill = torch.zeros(N, dtype=torch.long, device=pdev)
        self.cmd = torch.zeros(N, 2, device=pdev); self.target = self.ctl.target
        self.skill_t = torch.zeros(N, len(NAMES), device=pdev)

    def step(self, vx, wz, dt=0.02, live=None):
        vx = vx.to(self.pdev).float(); wz = wz.to(self.pdev).float()
        vx0, wz0 = vx, wz
        s = skill_of(vx, wz); vx, wz = clamp_cmd(vx, wz, s)
        if self.m_fa.any():          # fast student: no per-skill clamp
            vx = torch.where(self.m_fa, vx0.clamp(*FAST_VX), vx); wz = torch.where(self.m_fa, wz0.clamp(*FAST_WZ), wz)
        self.skill = s; self.cmd = torch.stack([vx, wz], -1)
        prop = self.ctl.prop().to(self.pdev)
        act = torch.zeros(self.N, 12, device=self.pdev)
        if self.m_st.any():
            if str(self.pdev) != "cpu": torch.cuda.synchronize()
            t0 = time.perf_counter()
            a_s = self.S.act(P.student_obs(prop, self.cmd, self.code[s]))
            if str(self.pdev) != "cpu": torch.cuda.synchronize()
            self.lat.append(time.perf_counter() - t0)
            act = torch.where(self.m_st[:, None], a_s, act)
        if self.m_fa.any():
            code_f = torch.where((vx < 0.05) & (wz.abs() < 0.10), 0.0, 2.0)
            o_f = P.student_obs(prop, self.cmd, code_f)
            if not self.f_rate:
                a_f = self.F.act(o_f); self.f_preds += 1
            else:      # same history update and one batched chain as Student.act (idx 8, obs_lag 1, goal_now)
                S_ = self.F.s
                if S_.hist is None: S_.reset(None, o_f)
                else:
                    S_.hist = torch.roll(S_.hist, -1, 1); S_.hist[:, -1] = o_f
                h_ = S_.hist[:, :-1].clone(); h_[:, :, 6:9] = o_f[:, None, 6:9]
                X_ = S_.predict(h_)
                new_ = (self.f_age >= self.f_k) if self.f_chunk is not None else torch.ones(self.N, dtype=torch.bool, device=self.pdev)
                if self.f_chunk is None: self.f_chunk = X_.clone()
                else: self.f_chunk[new_] = X_[new_]
                self.f_age[new_] = 0; self.f_preds += new_.long()
                a_f = self.f_chunk[torch.arange(self.N, device=self.pdev), 8 + self.f_age]
                self.f_age += 1
            act = torch.where(self.m_fa[:, None], a_f, act)
        if self.m_bd.any():
            self.bd_rec = self.S.board_record(P.student_obs(prop, self.cmd, self.code[s]))
            act = torch.where(self.m_bd[:, None], self.bd_hold, act)
        if self.m_te.any():
            for i, n in enumerate(NAMES):
                m = self.m_te & (s == i)
                if m.any(): act[m] = self.T[n].act(prop[m], self.cmd[m], self.t_ep[m])
        self.abuf = torch.roll(self.abuf, 1, 1); self.abuf[:, 0] = act
        a = self.abuf[torch.arange(self.N, device=self.pdev), self.dl].clamp(-100, 100)
        self.ctl.apply(a)
        self.t_ep += dt
        if live is not None:
            self.skill_t[torch.arange(self.N, device=self.pdev), s] += live.to(self.pdev).float() * dt

    def apply_board(self, i, a):
        """a board-computed action for env i, applied now (the other envs keep their current targets)"""
        self.bd_hold[i] = a.to(self.pdev)
        full = self.ctl.last.to(self.pdev).clone(); full[i] = self.bd_hold[i]
        self.ctl.apply(full)

    def tilt_up(self):
        q = self.rob.data.root_quat_w
        return 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)
