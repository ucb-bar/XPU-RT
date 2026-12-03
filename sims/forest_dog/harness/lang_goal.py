"""Language goal for ViPlanner (scenario 2): a spoken / typed command picks the GOAL, ViPlanner navigates to it.

Pipeline per robot (LangNav):
  text (from ASR) --parser--> intent {action: goto | follow | fork | stop | none, object: "<colour> <noun>"}
  intent + camera frames --grounder--> scored boxes of the object --depth back-projection--> world points
  world points --TargetMemory (clusters, evidence)--> committed target position
  target + trail map --> ViPlanner goal: a carrot on the chosen branch, an approach point next to the object, or stop.

Trail map prior: the robot knows the trail graph (main trail and the spur from the junction), as the forest_dog stack
already knows the trail centreline it takes its 5 m carrot goal from. The language component only chooses among the
map's branches and places stop points from its own perception; it never reads landmark positions or the episode route.

Execution per intent:
  fork    branch = the branch whose centreline past the junction passes nearest the committed marker; decided before
          the robot reaches the junction (else it stays on the main trail).
  goto    branch nearest the target; carrot on it until 4 m before the target's abeam point, then the approach point
          (standoff = estimated object radius + 0.5 m from its centre, on the trail side); within 1.0 m of the approach
          point a direct final approach (no ViPlanner), then turn in place to face the object and hold.
  follow  carrot capped at the target's abeam point on the branch; hold when within 0.4 m of it.
  stop    hold now.
  none    no change (non-command speech).
Before any command (or after `none`) the robot follows the main trail (the forest_dog default task).
"""
import math
import numpy as np

STANDOFF_PAD = 0.5
APPROACH_SWITCH = 4.0
FINAL_R = 1.0
HOLD_R = 0.4


class Route:
    """polyline with arc length, projection and point_at (numpy)"""

    def __init__(self, xy):
        xy = np.asarray(xy, np.float64)
        keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-6]
        self.xy = xy[keep]
        d = np.diff(self.xy, axis=0); self.seg = d; self.sl = np.linalg.norm(d, axis=1)
        self.s = np.r_[0.0, np.cumsum(self.sl)]; self.L = float(self.s[-1])

    def project(self, p):
        p = np.asarray(p, np.float64)
        t = np.clip(((p - self.xy[:-1]) * self.seg).sum(1) / self.sl ** 2, 0, 1)
        q = self.xy[:-1] + t[:, None] * self.seg
        dd = np.linalg.norm(q - p, axis=1); k = int(np.argmin(dd))
        return float(self.s[k] + t[k] * self.sl[k]), float(dd[k])

    def at(self, s):
        s = float(np.clip(s, 0, self.L - 1e-6))
        k = int(np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.sl) - 1))
        return self.xy[k] + (s - self.s[k]) / self.sl[k] * self.seg[k]


class TrailMap:
    """main trail + spur as two routes sharing the start; s_j = junction arc on the main trail"""

    def __init__(self, lay, branch_route):
        t, sp = lay["trail"], lay["spur"]
        self.s_j = float(lay["lang_v1"]["fork"]["s_j"])
        Lm = Route(np.stack([t["x"], t["y"]], 1)).L
        Ls = Route(np.stack([sp["x"], sp["y"]], 1)).L
        self.routes = {"main": Route(branch_route(lay, "main", Lm - 1e-3)), "spur": Route(branch_route(lay, "spur", Ls - 1e-3))}

    def nearest_branch(self, xy):
        """branch whose route passes nearest xy (the shared part before the junction counts as main)"""
        sm, dm = self.routes["main"].project(xy)
        ss, ds = self.routes["spur"].project(xy)
        if ss > self.s_j + 1.0 and ds < dm - 0.5:
            return "spur"
        return "main"


class TargetMemory:
    """world-frame clusters of grounded detections.
    rule "sum" (harness default): commit = most summed score with >= n_min hits, >= w_min summed score and >= 1 hit
    at range <= read_range (None: no range condition); switch when another cluster exceeds switch_ratio x the
    committed one.
    rule "mean": a cluster is eligible once it has >= n_min hits of which >= 1 at range <= read_range
    (close enough to read the object); commit = the eligible cluster with the highest mean score; switch when another
    eligible cluster's mean exceeds switch_ratio x the committed mean."""

    def __init__(self, r=1.5, n_min=3, w_min=1.0, switch_ratio=1.2, rule="mean", read_range=10.0):
        self.r, self.n_min, self.w_min, self.ratio, self.rule, self.read = r, n_min, w_min, switch_ratio, rule, read_range
        self.cl = []          # dict(xy, w, n, rad, t_last, near)
        self.committed = None

    def _val(self, c):
        return c["w"] / c["n"] if self.rule == "mean" else c["w"]

    def _ok(self, c):
        if self.rule == "mean":
            return c["n"] >= self.n_min and c["near"] >= 1
        return c["n"] >= self.n_min and c["w"] >= self.w_min and (self.read is None or c["near"] >= 1)

    def add(self, t, xy, score, rad, rng):
        wgt = score / max(1.0, rng / 6.0)
        for c in self.cl:
            if np.linalg.norm(c["xy"] - xy) < self.r:
                tot = c["wsum"] + wgt
                c["xy"] = (c["xy"] * c["wsum"] + xy * wgt) / tot; c["rad"] = (c["rad"] * c["wsum"] + rad * wgt) / tot
                c["wsum"] = tot; c["w"] += score; c["n"] += 1; c["t_last"] = t; c["near"] += int(rng <= self.read)
                break
        else:
            self.cl.append(dict(xy=np.asarray(xy, np.float64), w=score, wsum=wgt, n=1, rad=rad, t_last=t, near=int(rng <= self.read)))
        ok = [c for c in self.cl if self._ok(c)]
        if ok:
            best = max(ok, key=self._val)
            if self.committed is None or (best is not self.committed and self._val(best) > self.ratio * self._val(self.committed)):
                self.committed = best
                return True
        return False

    def summary(self):
        return [dict(xy=[round(float(v), 2) for v in c["xy"]], n=c["n"], mean=round(c["w"] / c["n"], 3), near=c["near"],
                     committed=c is self.committed) for c in sorted(self.cl, key=lambda c: -c["n"])[:12]]


class LangNav:
    def __init__(self, tmap, cfg=None):
        c = dict(det_thr=0.2, n_min=3, w_min=1.0, switch_ratio=1.2, rule="sum", read_range=10.0, max_range=25.0, min_range=0.4, carrot=5.0)
        c.update(cfg or {})
        self.c = c; self.map = tmap
        self.intent = dict(action="none", object="")
        self.branch = "main"; self.mem = None; self.mode = "trail"; self.events = []
        self.target = None; self.t_goal = None; self.hold_yaw = None; self._init = False

    # ---- events
    def set_intent(self, t, intent):
        self.events.append((round(t, 3), "intent", intent["action"], intent.get("object", "")))
        if intent["action"] == "none":
            return False
        self.intent = intent
        self.mem = TargetMemory(n_min=self.c["n_min"], w_min=self.c["w_min"], switch_ratio=self.c["switch_ratio"], rule=self.c["rule"], read_range=self.c["read_range"]) if intent["action"] in ("goto", "follow", "fork") else None
        self.target = None; self.hold_yaw = None
        if intent["action"] == "stop":
            self.mode = "hold"; self._goal_event(t, "stop")
        else:
            self.mode = "trail"
        return True

    def _goal_event(self, t, what):
        if self.t_goal is None:
            self.t_goal = t
        self.events.append((round(t, 3), "goal", what))

    def wants_frames(self):
        return self.mem is not None and self.mode in ("trail", "approach", "scan")

    def observe(self, t, dets, depth, K, cam_xy, cam_yaw, pose_xy):
        """dets: [(score, [x0, y0, x1, y1])] on the camera frame; depth: metric z-depth (H, W) of the same frame"""
        if self.mem is None:
            return
        H, W = depth.shape
        fx, cx, cy = K[0, 0], K[0, 2], K[1, 2]
        cyaw, syaw = math.cos(cam_yaw), math.sin(cam_yaw)
        for sc, b in dets:
            if sc < self.c["det_thr"]:
                continue
            x0, y0, x1, y1 = [int(round(v)) for v in b]
            x0, x1 = max(0, x0), min(W - 1, x1); y0, y1 = max(0, y0), min(H - 1, y1)
            if x1 <= x0 or y1 <= y0:
                continue
            dx, dy = (x1 - x0) // 4, (y1 - y0) // 4
            z = depth[y0 + dy: y1 - dy + 1, x0 + dx: x1 - dx + 1]
            z = z[np.isfinite(z) & (z > 0)]
            if not len(z):
                continue
            Z = float(np.percentile(z, 30))
            if not (self.c["min_range"] <= Z <= self.c["max_range"]):
                continue
            u = 0.5 * (x0 + x1)
            lat = -(u - cx) / fx * Z
            wx = cam_xy[0] + cyaw * Z - syaw * lat; wy = cam_xy[1] + syaw * Z + cyaw * lat
            rad = 0.5 * (x1 - x0) / fx * Z
            if self.mem.add(t, np.array([wx, wy]), float(sc), float(min(rad, 1.0)), Z):
                self._commit(t, pose_xy)

    def _commit(self, t, pose_xy):
        c = self.mem.committed
        self.target = dict(xy=c["xy"].copy(), rad=c["rad"])
        a = self.intent["action"]
        R0 = self.map.routes[self.branch]
        s_now, _ = R0.project(pose_xy)
        nb = self.map.nearest_branch(c["xy"])
        if nb != self.branch and s_now < self.map.s_j - 1.0:      # branch change only before the junction
            self.branch = nb
        self._goal_event(t, f"{a}:{self.branch}")

    def set_target(self, t, xy, rad, pose_xy):
        """oracle goal: the target position given directly (no grounding)"""
        self.mem = None
        self.target = dict(xy=np.asarray(xy, np.float64), rad=float(rad))
        R0 = self.map.routes[self.branch]
        s_now, _ = R0.project(pose_xy)
        nb = self.map.nearest_branch(self.target["xy"])
        if nb != self.branch and s_now < self.map.s_j - 1.0:
            self.branch = nb
        self._goal_event(t, f"{self.intent['action']}:{self.branch}:oracle")

    def wants_frames_(self):
        return self.wants_frames()

    def refresh_target(self):
        if self.mem is not None and self.mem.committed is not None and self.target is not None:
            self.target["xy"] = self.mem.committed["xy"].copy(); self.target["rad"] = self.mem.committed["rad"]

    # ---- goal for ViPlanner and overrides for the follower
    def goal(self, pose_xy, yaw):
        """-> ("goal", xy) | ("direct", (vx, wz)) | ("hold", (0, wz))"""
        self.refresh_target()
        if not self._init:      # start on the branch the robot stands on (a spawn past the junction is on the spur)
            self._init = True
            dm = self.map.routes["main"].project(pose_xy)[1]; ss, ds = self.map.routes["spur"].project(pose_xy)
            if ss > self.map.s_j + 1.0 and ds < dm - 0.3:
                self.branch = "spur"
        R = self.map.routes[self.branch]
        s, _ = R.project(pose_xy)
        a = self.intent["action"]
        if self.mode == "hold":
            if self.hold_yaw is not None:
                e = math.remainder(self.hold_yaw - yaw, 2 * math.pi)
                if abs(e) > 0.15:
                    return "hold", (0.0, float(np.clip(1.5 * e, -0.8, 0.8)) if abs(e) > 0.15 else 0.0)
            return "hold", (0.0, 0.0)
        if self.target is None and a in ("goto", "follow") and s >= R.L - 1.5:
            # end of the branch without a committed target: turn in place once (scan), then hold
            if self.mode != "scan":
                self.mode = "scan"; self.scan_left = 2 * math.pi; self.scan_yaw = yaw; self.events.append(("scan", round(s, 1)))
            self.scan_left -= abs(math.remainder(yaw - self.scan_yaw, 2 * math.pi)); self.scan_yaw = yaw
            if self.scan_left > 0:
                return "hold", (0.0, 0.5)
            self.mode = "hold"
            return "hold", (0.0, 0.0)
        if self.target is None or a == "fork":
            return "goal", R.at(s + self.c["carrot"])
        T = self.target["xy"]
        s_T, _ = R.project(T)
        if a == "follow":
            g = R.at(min(s + self.c["carrot"], s_T))
            if s >= s_T - HOLD_R:
                self.mode = "hold"; self.events.append(("hold", round(float(s_T - s), 2)))
                return "hold", (0.0, 0.0)
            return "goal", g
        # goto: approach point on the trail side of the object
        A = R.at(s_T)
        v = A - T; n = np.linalg.norm(v)
        v = v / n if n > 1e-3 else (np.asarray(pose_xy) - T) / max(1e-3, np.linalg.norm(np.asarray(pose_xy) - T))
        G = T + v * (self.target["rad"] + STANDOFF_PAD)
        dG = float(np.linalg.norm(G - np.asarray(pose_xy)))
        if self.mode == "trail" and s < s_T - APPROACH_SWITCH and dG > APPROACH_SWITCH:
            return "goal", R.at(min(s + self.c["carrot"], s_T - APPROACH_SWITCH + 1.0))
        self.mode = "approach"
        if dG < HOLD_R:
            self.mode = "hold"; self.hold_yaw = math.atan2(T[1] - pose_xy[1], T[0] - pose_xy[0])
            return self.goal(pose_xy, yaw)
        if dG < FINAL_R:
            hd = math.remainder(math.atan2(G[1] - pose_xy[1], G[0] - pose_xy[0]) - yaw, 2 * math.pi)
            vx = 0.0 if abs(hd) > 0.6 else min(0.3, dG)
            return "direct", (vx, float(np.clip(1.5 * hd, -0.8, 0.8)))
        return "goal", G
