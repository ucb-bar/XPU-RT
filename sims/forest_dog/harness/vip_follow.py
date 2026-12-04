"""Path follower: numpy port of the release's Isaac Lab PathFollowerCommandGenerator
(omniverse/extension/omni.viplanner/omni/viplanner/viplanner/mdp/commands/path_follower_command_generator.py, itself
the CMU pathFollower), path_frame "world", two_way_drive False, dynamic_lookahead False, autonomyMode False,
called at the locomotion command rate (50 Hz, as the release's NavigationAction with low_level_decimation 4 at 200 Hz).
Parameters: the release's cfg defaults with the demo's lookAheadDistance 1.0; maxSpeed = the study's nominal speed V.
Output per env: (vx, wz) in the base frame (the release's twist[0], twist[2]; vy is always 0).
"""
import math
import numpy as np


class Follower:
    def __init__(self, n, maxSpeed=0.8, lookAheadDistance=1.0, maxAccel=2.5 / 100.0, joyYaw=1.0, yawRateGain=7.0,
                 stopYawRateGain=7.0, maxYawRate=90.0 * math.pi / 360, dirDiffThre=0.7, stopDisThre=0.2,
                 slowDwnDisThre=0.3, noRotAtGoal=True, autonomyMode=False):
        self.n = n
        self.c = dict(maxSpeed=maxSpeed, lookAheadDistance=lookAheadDistance, maxAccel=maxAccel, joyYaw=joyYaw,
                      yawRateGain=yawRateGain, stopYawRateGain=stopYawRateGain, maxYawRate=maxYawRate,
                      dirDiffThre=dirDiffThre, stopDisThre=stopDisThre, slowDwnDisThre=slowDwnDisThre,
                      noRotAtGoal=noRotAtGoal, autonomyMode=autonomyMode)
        self.speed = np.zeros(n)
        self.vmax = np.full(n, float(maxSpeed))      # per-env maxSpeed (hard-smoke speed sweep: arm key "speed")
        self.look = np.full(n, float(lookAheadDistance))   # per-env lookAheadDistance (loco-fast: arm key "look")
        # netfid: curvature pure pursuit per env (arm key "pp", weave-diag RECOMMENDED_FOLLOWER.md, riskybird-sim weave-diag
        # af83d5f): L = clip(1.5 s x maxSpeed, 1.5, 3.0) m, target = the same farthest plan point within L, wz = 2 max(vx, 0.3)
        # sin(alpha) / L, |wz| <= 0.785 rad/s, |dwz/dt| <= 2.0 rad/s^2; vx from the release logic above, unchanged
        self.pp = np.zeros(n, bool); self.wpp = np.zeros(n); self.pp_wmax = 0.785; self.pp_wacc = 2.0

    def compute(self, i, path_w, pos, quat, dt):
        """path_w (N, 3) world (env-local) path of env i, robot base position pos (3,) and quaternion wxyz (4,)."""
        c = self.c
        if path_w is None or len(path_w) <= 1:
            self.speed[i] = 0.0
            return 0.0, 0.0
        w, x, y, z = quat
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        P = (np.asarray(path_w, np.float64) - np.asarray(pos, np.float64)) @ R        # world -> base: R^T (p - pos)
        N = len(P)
        max_speed = float(self.vmax[i])
        if self.pp[i]:
            self.look[i] = float(np.clip(1.5 * max_speed, 1.5, 3.0))
        distance_end_point = float(np.linalg.norm(P[-1, :2]))
        dis_all = np.linalg.norm(P[:, :2], axis=1)
        order = np.argsort(dis_all, kind="stable")
        sd = dis_all[order].copy()
        sd[sd > self.look[i]] = 0.0
        j = int(np.argmax(sd)); dis_max = float(sd[j])
        tgt = P[order[j], :2]
        direction_diff = -math.atan2(tgt[1], tgt[0])
        if abs(direction_diff) < 2.0 * c["maxAccel"]:
            yaw_rate = -c["stopYawRateGain"] * direction_diff
        else:
            yaw_rate = -c["yawRateGain"] * direction_diff
        yaw_rate = max(-c["maxYawRate"], min(c["maxYawRate"], yaw_rate))
        if not c["autonomyMode"] and max_speed == 0.0:
            yaw_rate = c["maxYawRate"] * c["joyYaw"]
        if N <= 1:
            yaw_rate = 0.0; max_speed = 0.0
        elif c["noRotAtGoal"] and dis_max < c["stopDisThre"]:
            yaw_rate = 0.0
        if distance_end_point / c["slowDwnDisThre"] < max_speed:
            max_speed *= distance_end_point / c["slowDwnDisThre"]
        at_max = abs(direction_diff) < c["dirDiffThre"] and dis_max > c["stopDisThre"]
        s = self.speed[i]
        if at_max:
            if s < max_speed:
                s += c["maxAccel"]
            elif s > max_speed:
                s -= c["maxAccel"]
        else:
            if s <= 0:
                s += c["maxAccel"]
            elif s > 0:
                s -= c["maxAccel"]
        self.speed[i] = s
        vx = s
        if abs(s) < c["maxAccel"] * dt:
            vx = 0.0
        if abs(s) > self.vmax[i]:
            vx = float(self.vmax[i])
        if self.pp[i]:
            w_ = float(np.clip(2.0 * max(vx, 0.3) * math.sin(math.atan2(tgt[1], tgt[0])) / self.look[i], -self.pp_wmax, self.pp_wmax))
            w_ = self.wpp[i] + float(np.clip(w_ - self.wpp[i], -self.pp_wacc * dt, self.pp_wacc * dt))
            self.wpp[i] = w_; yaw_rate = w_
        return float(vx), float(yaw_rate)
