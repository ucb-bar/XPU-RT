"""Contact test analysis: for each contact-test record (fgcl --spawn ... --no_obstacle_term 1 --traj_hz 20), the trunk's
penetration into the target object's rendered samples over time (Go1 trunk collision box, yaw-only pose from the
trajectory log; roll / pitch are not logged), its closest approach, its progress along the spawn heading, and the
logged object contact forces.
python -m fg2.contact_report <seed>:<obj index>:<jsonl> ..."""
import json, math, sys
import numpy as np
from scipy.spatial import cKDTree

from .common import TRUNK_HALF
from .layout_v2 import make_layout_v2, trail_grid
from . import samples as SM


def analyse(seed, idx, path):
    lay = make_layout_v2(seed); TG = trail_grid(lay)
    ob = lay["objects"][idx]
    X = SM.world_band(ob, TG, -10.0, 1.5)
    kd = cKDTree(X)
    top = float((X[:, 2] - TG.height(X[:, 0], X[:, 1])).max())
    half = np.array(TRUNK_HALF)
    out = []
    for line in open(path):
        r = json.loads(line)
        T = r["traj"]
        x0, y0, yaw0 = T[0][1], T[0][2], T[0][7]
        u = np.array([math.cos(yaw0), math.sin(yaw0)])
        pen, appr, prog, climb = 0.0, 1e9, 0.0, 0.0
        for q in T:
            p = np.array([q[1], q[2], q[8]]); c, s = math.cos(q[7]), math.sin(q[7])
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
            d, _ = kd.query(p); appr = min(appr, float(d))
            idx_ = kd.query_ball_point(p, float(np.linalg.norm(half)))
            if idx_:
                Q = (X[idx_] - p) @ R
                ins = np.all(np.abs(Q) <= half, 1)
                if ins.any():
                    pen = max(pen, float((half - np.abs(Q[ins])).min(1).max()))
            prog = max(prog, float((p[:2] - [x0, y0]) @ u))
            climb = max(climb, float(q[9]))
        c_ = r.get("contacts") or {}
        out.append(dict(file=path.split("/")[-1], env=r.get("env_variant"), obj=f"{ob['kind']}:{ob['id']}:{idx}",
                        obj_top_m=round(top, 3), obj_dist_from_spawn=round(float(np.hypot(ob["x"] - x0, ob["y"] - y0)), 3),
                        max_trunk_penetration_m=round(pen, 3), closest_trunk_centre_to_surface_m=round(appr, 3),
                        max_progress_m=round(prog, 3), max_trunk_height_m=round(climb, 3), outcome=r["outcome"],
                        foot_on_object_samples=c_.get("foot_obj"), body_object_contact_samples=c_.get("body_obj"),
                        n_samples=c_.get("n"), first_events=(c_.get("events") or [])[:4],
                        obstacle_log_first=(r.get("obstacle_log") or [])[:2]))
    return out


if __name__ == "__main__":
    for a in sys.argv[1:]:
        sd, i, f = a.split(":", 2)
        for o in analyse(int(sd), int(i), f):
            print(json.dumps(o))
