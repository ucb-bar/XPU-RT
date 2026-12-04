"""Go1 locomotion node for the forest closed loop (g2cl.py): the navigator's command -> skill -> teacher or diffusion student.

  Loco(rob, N, kinds, delays, teachers, student)   kinds per env: "student" | "teacher" | "kin"
  .step(vx, wz)   call at 50 Hz before the 4 physics steps: reads proprioception (with mjlab's sensor noise), picks the
                  skill from the command (skill_of), runs the policy, applies the action (optionally delayed by `delays`
                  control periods), sets joint targets.
Skill rule (Stage 3 freeze): stand if vx < 0.05 and |wz| < 0.10; turn if vx < 0.30; curve if |wz| > 0.40; else trot.
The student gets goal (vx, wz, code) with code 0 for stand and 2 for the trot family (walk, code 1, is not used here).
"""
import math, time, torch
import policies as P
import go1_isaac as G

NAMES = list(P.SKILLS)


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
    def __init__(self, rob, N, kinds, delays, teachers=None, student=None, pdev="cuda:0", seed=0):
        self.rob, self.N, self.pdev = rob, N, pdev
        self.ctl = G.Go1Ctl(rob, N, noise=True, seed=seed)
        self.kind = kinds; self.T = teachers or {}; self.S = student
        self.m_st = torch.tensor([k == "student" for k in kinds], device=pdev)
        self.m_te = torch.tensor([k == "teacher" for k in kinds], device=pdev)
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
        s = skill_of(vx, wz); vx, wz = clamp_cmd(vx, wz, s)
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
