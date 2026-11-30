"""Unitree Go1 in Isaac Lab with the mjlab (MuJoCo) actuator model, observation and action definitions.

  go1_cfg(prim_path, z0)     Isaac Lab's UNITREE_GO1_CFG with the actuator network replaced by an implicit PD of mjlab's
                             gains, effort limits and armature; mjlab's default pose.
  Go1Ctl(rob, N)             prop() = the 42 proprioceptive numbers in MuJoCo joint order with mjlab's sensor noise;
                             apply(a) sets joint targets default + scale * a; matches joint limits to the MJCF.
"""
import math, torch
import policies as P


def go1_cfg(prim_path="{ENV_REGEX_NS}/Robot", z0=0.32, act="implicit"):
    from isaaclab.actuators import ImplicitActuatorCfg, IdealPDActuatorCfg
    from isaaclab_assets.robots.unitree import UNITREE_GO1_CFG
    kind = {"hip": 0, "thigh": 1, "calf": 2}
    d = lambda vals: {f".*_{k}_joint": float(vals[i]) for k, i in kind.items()}
    if act == "implicit":
        A = ImplicitActuatorCfg(joint_names_expr=[".*_joint"], stiffness=d(P.KP), damping=d(P.KD), effort_limit_sim=d(P.EFFORT),
                                velocity_limit_sim=100.0, armature=d(P.ARMATURE), friction=0.0)
    else:
        A = IdealPDActuatorCfg(joint_names_expr=[".*_joint"], stiffness=d(P.KP), damping=d(P.KD), effort_limit=d(P.EFFORT),
                               velocity_limit=100.0, armature=d(P.ARMATURE), friction=0.0)
    cfg = UNITREE_GO1_CFG.replace(prim_path=prim_path, actuators={"legs": A})
    cfg.init_state.pos = (0.0, 0.0, z0)
    cfg.init_state.joint_pos = {n: q for n, q in zip(P.JOINTS, P.DEFAULT_Q)}
    cfg.soft_joint_pos_limit_factor = 1.0
    # PhysX solver 8 position / 1 velocity iterations (Stage T diagnosis 2026-11-26: Isaac Lab's Go1 default 4 / 0 makes the
    # MuJoCo-trained trot fall on steep descents, 2.06 falls/min at -25 %; 8 / 1 gives 0.04, MuJoCo 0)
    cfg.spawn.articulation_props.solver_position_iteration_count = 8
    cfg.spawn.articulation_props.solver_velocity_iteration_count = 1
    return cfg


class Go1Ctl:
    NOISE = (0.2, 0.05, 0.01, 1.5)      # gyro, gravity, joint pos, joint vel (uniform +-), as mjlab's actor group

    def __init__(self, rob, N, noise=True, seed=0, set_limits=True):
        self.rob, self.N, self.noise = rob, N, noise
        names = list(rob.joint_names)
        self.idx = torch.tensor([names.index(n) for n in P.JOINTS], device=rob.device)
        self.q0 = torch.tensor(P.DEFAULT_Q, device=rob.device)
        self.scale = torch.tensor(P.ACTION_SCALE, device=rob.device)
        self.last = torch.zeros(N, 12, device=rob.device)
        self.target = rob.data.default_joint_pos.clone()
        self.gen = torch.Generator(device=rob.device).manual_seed(seed)
        if set_limits:
            lim = rob.data.joint_pos_limits.clone()
            lim[:, self.idx, 0] = torch.tensor([r[0] for r in P.JOINT_RANGE], device=rob.device)
            lim[:, self.idx, 1] = torch.tensor([r[1] for r in P.JOINT_RANGE], device=rob.device)
            rob.write_joint_position_limit_to_sim(lim)

    def _u(self, shape, a):
        return (torch.rand(shape, device=self.rob.device, generator=self.gen) * 2 - 1) * a if self.noise else 0.0

    def prop(self):
        d = self.rob.data
        return torch.cat([d.root_ang_vel_b + self._u((self.N, 3), self.NOISE[0]),
                          d.projected_gravity_b + self._u((self.N, 3), self.NOISE[1]),
                          d.joint_pos[:, self.idx] - self.q0 + self._u((self.N, 12), self.NOISE[2]),
                          d.joint_vel[:, self.idx] + self._u((self.N, 12), self.NOISE[3]),
                          self.last], -1)

    def apply(self, action):
        self.last = action.to(self.rob.device).clone()
        self.target[:, self.idx] = self.q0 + self.scale * self.last
        self.rob.set_joint_position_target(self.target)

    def reset(self, ids):
        self.last[ids] = 0.0; self.target[ids] = self.rob.data.default_joint_pos[ids]
