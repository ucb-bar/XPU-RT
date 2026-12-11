"""Rose-lite schedule walk of the navigation jobs for one env (netfid amendment 9; pure Python, no Isaac / torch).

The walker (case-k1's shared riskybird_sim/loco/rose_walk.py, RoseWalk(mode_walk, t0).events(t_a, t_b) ->
(time_s, 'start' | 'end', role, job, inst, chain)) walks every job instance of a mode's accepted XPU-RT schedule (k1-optab
t9c "walk" entries). NavWalk turns those events into the closed loop's semantics (the original XPU-RT forest-trail rose-lite
replay, sims/scripts/utils/schedule_dispatch.py: sample inputs at job start, apply output at job end):

  depth   start: samples the camera frame (and the camera pose) -> runs the depth network; end: raw depth available
  post    start: takes the latest available raw depth -> metric scale; end: scaled depth available (no post job in the
          schedule: depth's end publishes the scaled depth directly)
  seg     start: samples the camera frame -> segmenter; end: semantics available
  yolo    start: samples the camera frame -> detector boxes; end: the safety gate ranges the boxes with the latest
          available scaled depth and applies the observation (stamped with the YOLO frame's time)
  planner start: samples robot pose / goal and the latest available scaled depth (+ semantics) -> plan; end: the path
          reaches the follower
Everything else (student, MPC, support, map, VAD) is ignored here. Until an output's end, consumers use the previous one.
Events in one step are applied in time order, ends before starts at equal times (an output that ends at the instant a
consumer starts is visible to it). Sensor / state sampling (Dima's rule, 2026-12-04): the camera frame and the robot state
a job reads are the snapshot at the last 10 ms step <= its planned start (the caller keeps the snapshots); upstream
outputs are the latest available at the planned start; outputs land at the planned end (5 ms physics step here).
"""


class NavWalk:
    NAV_ROLES = ("depth", "post", "seg", "yolo", "planner")

    def __init__(self, walker, cb, has_post, needs_seg):
        """walker: RoseWalk-like (events(t_a, t_b)); cb: object with depth_start(t), seg_start(t), yolo_start(t),
        yolo_end(out, dav, t), plan_start(t, dav, sav), plan_end(out, t), post(draw) -> dav."""
        self.W, self.cb, self.has_post, self.needs_seg = walker, cb, has_post, needs_seg
        self.draw = self.dav = self.sav = None
        self.inflight = {}      # (role, job) -> FIFO of in-flight outputs (the walker's inst is per job, not per epoch)
        self.log = dict(starts={r: 0 for r in self.NAV_ROLES}, ends={r: 0 for r in self.NAV_ROLES}, plan_skipped_no_input=0)

    def step(self, t_a, t_b):
        ev = sorted(self.W.events(t_a, t_b), key=lambda e: (e[0], 0 if e[1] == "end" else 1))
        for ts, kind, role, job, inst, chain in ev:
            if role not in self.NAV_ROLES:
                continue
            key = (role, job)
            if kind == "end":
                if not self.inflight.get(key):
                    continue
                out = self.inflight[key].pop(0); self.log["ends"][role] += 1
                if role == "depth":
                    if self.has_post: self.draw = out
                    else: self.dav = self.cb.post(out)
                elif role == "post": self.dav = out
                elif role == "seg": self.sav = out
                elif role == "yolo": self.cb.yolo_end(out, self.dav, ts)
                elif role == "planner": self.cb.plan_end(out, ts)
            else:
                if role == "depth": out = self.cb.depth_start(ts)
                elif role == "post":
                    if self.draw is None: continue
                    out = self.cb.post(self.draw)
                elif role == "seg": out = self.cb.seg_start(ts)
                elif role == "yolo": out = self.cb.yolo_start(ts)
                else:
                    if self.dav is None or (self.needs_seg and self.sav is None):
                        self.log["plan_skipped_no_input"] += 1; continue
                    out = self.cb.plan_start(ts, self.dav, self.sav)
                self.inflight.setdefault(key, []).append(out); self.log["starts"][role] += 1
