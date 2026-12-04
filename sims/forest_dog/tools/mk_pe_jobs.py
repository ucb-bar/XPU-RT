#!/usr/bin/env python3
"""planner-eval stage 1 job list: one job per (trail, seed, speed) on held-out test trails, every arm of
arms/pe_s1_v{speed}.json as one environment (reps 1), dynamic agents of $DYN_SPEC (pe_dyn = dyn_v2), goal 40 m,
episode cap 1.6 x goal / v + 6 s. seed = --rep0 (spawn and dynamic-agent draw 7000 + 10 trail + rep0).
  mk_pe_jobs.py OUT.txt --trails 31020-31039 --seeds 0,1 --speeds 1.0,1.5 [--video 31020:0]"""
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--trails", default="31020-31039")
ap.add_argument("--seeds", default="0,1"); ap.add_argument("--speeds", default="1.0,1.5"); ap.add_argument("--video", default="")
a = ap.parse_args()
lo, hi = map(int, a.trails.split("-")); vid = set(a.video.split(",")) if a.video else set()
L = []
for s in [int(x) for x in a.seeds.split(",")]:
    for tr in range(lo, hi + 1):
        for v in [float(x) for x in a.speeds.split(",")]:
            ep = round(1.6 * 40 / v + 6)
            line = (f"--env forest_ground_v2 --arms @{{ARMSDIR}}/pe_s1_v{v:.1f}.json --trail_seed {tr} --pr_split test --reps 1 --rep0 {s} "
                    f"--speed {v} --episode_s {ep} --goal_len 40 --cam_period 0.05 --people 0 --dyn @{{DYN}} --traj_hz 20 "
                    f"--out {{RUNS}}/s1_{tr}_r{s}_v{v:.1f}.jsonl")
            if f"{tr}:{s}" in vid:
                line += " --video_envs 0,1,2,3,4,5,6,7,8 --chase 1 --video_dir {RUNS}/video"
            L.append(line)
open(a.out, "w").write("\n".join(L) + "\n"); print(a.out, len(L), "jobs")
