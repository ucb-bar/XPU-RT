#!/usr/bin/env python3
"""Garden unit check of the netfid schedule walk (nav_walk.NavWalk over the shared rose_walk.RoseWalk) against the Gantt:
every nav job samples its inputs at its planned start and publishes at its planned end, stepped at the 5 ms physics dt.
  ut_nav_walk.py SPEC_JSON EPOCH_MS [SPEC_JSON EPOCH_MS ...]   (accepted scheduled_spec files; walk via jobs_from_spec)
Checks, over 3 s from t0 = 0.3 s:
  (1) each nav job's sampled start / applied end equals the first 5 ms step at or after its planned start / end;
  (2) each planner start consumed the depth (post) output whose end is the latest at or before that start, and the
      semantics likewise; (3) each YOLO end ranged with the latest depth output available at that end;
  (4) each path applied at a planner end is the one computed at that planner's start.
"""
import json, math, sys
sys.path.insert(0, "/scratch2/dima/netfid_sweep/XPU-RT-k1t/sims/forest_dog/harness")
import rose_walk as RW, nav_walk as NW

DT, T0, DUR = 0.005, 0.3, 3.0
step_of = lambda x: round(math.ceil(round((x - T0) / DT, 9)) * DT + T0, 9)     # first physics step at or after x (walk anchored at T0)
for spec_f, E in zip(sys.argv[1::2], map(float, sys.argv[2::2])):
    if ":" in spec_f:      # SCHED.json:MODE -> the mode's "walk" entry (k1-optab t9c), EPOCH_MS ignored
        f_, m_, *k_ = spec_f.split(":"); w = json.load(open(f_))["modes"][m_][k_[0] if k_ else "walk"]; E = float(w["epoch_ms"])
    else:
        w = RW.jobs_from_spec(json.load(open(spec_f)), E, 1000.0)
    nav = [j for j in w["jobs"] if j["role"] in NW.NavWalk.NAV_ROLES]
    has_post = any(j["role"] == "post" for j in nav); needs_seg = any(j["role"] == "seg" for j in nav)
    log = []; clock = {"t": T0}
    class CB:
        def depth_start(s, ts): log.append(("depth_s", clock["t"], ts)); return dict(id=("D", clock["t"]))
        def post(s, d): return dict(d, post=True)
        def seg_start(s, ts): log.append(("seg_s", clock["t"], ts)); return dict(id=("S", clock["t"]))
        def yolo_start(s, ts): log.append(("yolo_s", clock["t"], ts)); return dict(id=("Y", clock["t"]))
        def yolo_end(s, o, dav, ts): log.append(("yolo_e", clock["t"], ts, o["id"], dav and dav["id"]))
        def plan_start(s, ts, dav, sav): log.append(("plan_s", clock["t"], ts, dav["id"], sav and sav["id"])); return dict(id=("P", clock["t"]))
        def plan_end(s, o, ts): log.append(("plan_e", clock["t"], ts, o["id"]))
    nw = NW.NavWalk(RW.RoseWalk(w, T0), CB(), has_post, needs_seg)
    t = T0
    while t < T0 + DUR - 1e-9:
        clock["t"] = round(t, 9); nw.step(t - DT, t); t += DT
    bad = []
    for e in log:      # (1) sampled / applied at the first step at or after the planned time
        if abs(e[1] - step_of(e[2])) > 1e-6: bad.append(("time", e[:3]))
    # (2)-(4) data flow vs the Gantt: depth output = depth end (or its post's end); planner consumes the latest one at its start
    dep_end = sorted({x[0]: x for x in []}.values())
    avail_D, avail_S, outs = [], [], {}
    ev = sorted(RW.RoseWalk(w, T0).events(T0 - 1e-9, T0 + DUR), key=lambda e: (e[0], 0 if e[1] == "end" else 1))
    pend_D = {}; last_raw = None; flowbad = 0
    for ts, kind, role, job, inst, ch in ev:
        if role == "depth" and kind == "start": pend_D[(job, inst)] = ("D", step_of(ts))
        if role == "depth" and kind == "end" and (job, inst) in pend_D:
            if has_post: last_raw = pend_D.pop((job, inst))
            else: avail_D.append((step_of(ts), pend_D.pop((job, inst))))
        if role == "post" and kind == "start" and last_raw is not None: pend_D[(job, inst)] = last_raw
        if role == "post" and kind == "end" and (job, inst) in pend_D: avail_D.append((step_of(ts), pend_D.pop((job, inst))))
        if role == "seg" and kind == "start": pend_D[(job, inst)] = ("S", step_of(ts))
        if role == "seg" and kind == "end" and (job, inst) in pend_D: avail_S.append((step_of(ts), pend_D.pop((job, inst))))
    latest = lambda L, x: max([v for tt, v in L if tt <= x + 1e-9], key=lambda v: v[1], default=None)
    for e in log:
        if e[0] == "plan_s":
            if e[3] != latest(avail_D, e[1]) or (needs_seg and e[4] != latest(avail_S, e[1])): flowbad += 1; print("    FLOW plan", e, latest(avail_D, e[1]), latest(avail_S, e[1])) if flowbad <= 3 else None
        if e[0] == "yolo_e" and e[4] is not None and e[4] != latest(avail_D, e[1]): flowbad += 1
    ps = {e[1]: e[3] for e in log if e[0] == "plan_s"}
    pe = [e for e in log if e[0] == "plan_e"]
    pairbad = sum(1 for e in pe if e[3][1] not in ps)
    roles = sorted({j["role"] for j in nav})
    print(f"{spec_f.split('tables/')[-1]}: epoch {E} ms, nav roles {roles}, events {len(log)} | time mismatches {len(bad)}, "
          f"data-flow mismatches {flowbad}, plan pairing mismatches {pairbad}; plans {len(pe)}, walk log {nw.log}")
    ages = [e[1] - [x for x in log if x[0] == 'plan_s' and x[3] and False] for e in []]
    for b in bad[:5]: print("   ", b)
    # plan age at use: applied time - capture time of the depth frame it used
    cap = {e[1]: e[3][1] for e in log if e[0] == "plan_s"}
    age = [1e3 * (e[1] - cap[e[3][1]]) for e in pe if e[3][1] in cap]
    if age: print(f"    plan age at use (ms, apply - depth step): min {min(age):.0f} median {sorted(age)[len(age)//2]:.0f} max {max(age):.0f}")
    sh = {}
    for e in log:      # sampling shift: planned start - last 10 ms grid step <= start (the snapshot the job reads)
        if e[0].endswith("_s"): sh.setdefault(e[0][:-2], []).append(1e3 * (e[2] - math.floor(round(e[2] / 0.01, 9)) * 0.01))
    print("    sampling shift ms (start - snapshot), max / mean per role:", {r: (round(max(v), 2), round(sum(v) / len(v), 2)) for r, v in sorted(sh.items())})
