"""Isaac rendering of forest_ground_v2 people: forest2's PeopleRenderer (people_f2.py, verbatim copy) with per-env
poses and one SkelAnimation per (person, env), because v2 people react to each env's robot."""
import math
import numpy as np

import people_f2 as PF


class PeopleRendererV2(PF.PeopleRenderer):
    def __init__(self, people, env_paths, ground_fn, PS):
        super().__init__(people, env_paths, ground_fn=ground_fn)
        from pxr import Usd, UsdSkel, Vt
        self.PS = PS
        self.eposes = []
        for i, row in enumerate(self.prims):
            clip = self.clips[i]
            if clip is None or self.poses[i] is None:
                self.eposes.append(None); continue
            lst = []
            for e, prim in enumerate(row):
                pose = UsdSkel.Animation.Define(self.stage, f"/World/people_pose_{i:02d}_e{e:03d}")
                pose.CreateJointsAttr(Vt.TokenArray(clip["joints"]))
                pose.CreateScalesAttr(Vt.Vec3hArray([(1, 1, 1)] * len(clip["joints"])))
                skel = next(p for p in Usd.PrimRange(prim) if p.IsA(UsdSkel.Skeleton))
                UsdSkel.BindingAPI.Apply(skel).CreateAnimationSourceRel().SetTargets([pose.GetPath()])
                lst.append(pose)
            self.eposes.append(lst)
        self.update(0.0)

    def update(self, t):
        if not hasattr(self, "PS"):
            return super().update(t)
        from pxr import Gf, UsdGeom, Vt
        XY, HD, MV = self.PS.xy(), self.PS.heading(), self.PS.moved()
        for i, person in enumerate(self.people):
            clip = self.clips[i]
            for e, prim in enumerate(self.prims[i]):
                x, y = float(XY[e, i, 0]), float(XY[e, i, 1]); h = float(HD[e, i])
                w, z = math.cos((h + PF.CHARACTER_YAW) / 2), math.sin((h + PF.CHARACTER_YAW) / 2)
                xf = UsdGeom.Xformable(prim)
                ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
                if "xformOp:translate" in ops:
                    ops["xformOp:translate"].Set(Gf.Vec3d(x, y, self._gz(x, y)))
                if "xformOp:orient" in ops:
                    val = ops["xformOp:orient"].Get()
                    ops["xformOp:orient"].Set(Gf.Quatd(w, 0, 0, z) if isinstance(val, Gf.Quatd) else Gf.Quatf(w, 0, 0, z))
                if clip is None or self.eposes[i] is None:
                    continue
                if person.kind == "walk":
                    f = int(float(MV[e, i]) * clip["frames_per_m"]) % clip["n"]
                else:
                    f = int((t + 3.0 * i) * clip["fps"]) % clip["n"]
                pose = self.eposes[i][e]
                pose.GetRotationsAttr().Set(clip["rot"][f * clip["J"]:(f + 1) * clip["J"]])
                pose.GetTranslationsAttr().Set(Vt.Vec3fArray.FromNumpy(clip["trans"][f]))


class PTv2:
    """stands in for people.PeopleTorch: xy(t) -> (N, P, 2) torch tensor of the current per-env positions"""

    def __init__(self, PS, device):
        self.PS, self.device = PS, device
        self.people = PS.ppl

    def xy(self, t=None):
        import torch
        return torch.tensor(self.PS.xy(), device=self.device, dtype=torch.float32)


def install_oracle_points(AV):
    """avoid.oracle_points accepting per-env people (n, P, 2) as well as (P, 2)"""
    import torch
    f0 = AV.oracle_points

    def oracle_points(p_xy, yaw, people_xy, hfov=math.radians(60), rmax=20.0):
        if people_xy.dim() == 2:
            return f0(p_xy, yaw, people_xy, hfov=hfov, rmax=rmax)
        n, P = p_xy.shape[0], people_xy.shape[1]
        d = people_xy - p_xy[:, None]
        c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
        xb = c * d[..., 0] + s * d[..., 1]; yb = -s * d[..., 0] + c * d[..., 1]
        vis = (xb > 0.3) & (xb < rmax) & (torch.atan2(yb.abs(), xb) < hfov / 2)
        pts = torch.zeros(n, AV.K, 2, device=p_xy.device); ok = torch.zeros(n, AV.K, dtype=torch.bool, device=p_xy.device)
        m = min(P, AV.K)
        pts[:, :m] = people_xy[:, :m]; ok[:, :m] = vis[:, :m]
        return pts, ok
    AV.oracle_points = oracle_points
