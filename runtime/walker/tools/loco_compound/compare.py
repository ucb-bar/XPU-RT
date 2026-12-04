#!/usr/bin/env python3
"""loco-compound phase 2: board vs host plan, per run and mode (E, V, X, X+C), from the analyze_run.py metrics and the plan's
params.json -> results/board_vs_plan.md, results/board_runs.json.
  compare.py TAG:ARM:RUNDIR ..."""
import json, sys

W = "/scratch2/dima/loco_compound/board"
import os
VAR = os.environ.get("LC_VARIANT", "")
PAR = json.load(open(f"{W}/results/params{VAR}.json"))["arms"]
rows, md, allm = [], [], {}


def f(x, n=2):
    return "-" if x is None else (f"{x:.{n}f}" if isinstance(x, (int, float)) else str(x))


md.append("| run | arm | phase | NPU busy board / plan (100 ms max board / plan) | A78C busy board / plan (max) | GPU busy board / plan (max) | "
          "student ms p99 / max board, plan max | perception ms p50 / max board, plan | MPC plan ms p50 / p99 board | misses | sheds | "
          "W above idle board / model |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for spec in sys.argv[1:]:
    tag, arm, run = spec.split(":", 2)
    M = json.load(open(f"{run}/{tag}_metrics.json"))
    allm[tag] = M
    P = PAR[arm]["modes"]
    for p in M["phases"]:
        key = "X+C" if p["mode"].startswith("X+C") else p["mode"]
        pl = P[key]
        U = pl["util"]
        b, bm = p["busy"], p["busy_100ms_max"]
        cell = lambda d: f"{f(b[d])} / {f(U[d]['mean'])} ({f(bm.get(d))} / {f(U[d]['frame_max'])})"
        st, pr = p["student_resp_ms"], p["perception_resp_ms"]
        ppl = pl["perception_resp_ms"] or {}
        md.append(f"| {tag} | {arm} | {p['phase']} {p['t0']:.1f}-{p['t1']:.1f} s | {cell('NPU')} | {cell('A78C')} | {cell('GPU')} | "
                  f"{f(st['p99'])} / {f(st['max'])}, {f((pl['student_resp_ms'] or {}).get('max'))} | "
                  f"{f(pr['p50'], 1)} / {f(pr['max'], 1)}, {f(ppl.get('p50'), 1)} / {f(ppl.get('max'), 1)} | "
                  f"{f(p['mpc_plan_ms']['p50'])} / {f(p['mpc_plan_ms']['p99'])} | {p['misses'] or 0} | {p['sheds'] or 0} | "
                  f"{f(p['power_meas_W'])} / {f(p['power_model_W'])} |")
md.append("\n| run | arm | EOU -> goal ms board / plan | ASR ms (status) | parser start / end ms | MPC max plan gap ms (in command) | "
          "MPC misses / sheds | first support / MPC output after X arrival ms | idle W | whole-run W above idle |")
md.append("|---|---|---|---|---|---|---|---|---|---|")
for spec in sys.argv[1:]:
    tag, arm, run = spec.split(":", 2)
    M = allm[tag]
    c, g, l = M["command"], M["mpc_gaps"], M["switch_lag"]
    mp = l.get("mpc") or l.get("mpcg") or {}
    md.append(f"| {tag} | {arm} | {f(c.get('goal_ms'), 1)} / {f(c.get('planned_goal_ms'), 1)} | {f(c.get('asr_ms'), 1)} "
              f"({'shed' if c.get('asr_status') == 2 else 'ran'}) | {f(c.get('parser_start_ms'), 1)} / {f(c.get('parser_end_ms'), 1)} | "
              f"{f(g.get('max_gap_ms'), 1)} ({f(g.get('max_gap_in_command_ms'), 1)}) | {g.get('mpc_jobs_missed')} / {g.get('mpc_jobs_shed')} | "
              f"{f((l.get('sup') or {}).get('first_output_after_arrival_ms'), 1)} / {f(mp.get('first_output_after_arrival_ms'), 1)} | "
              f"{f(M['idle_W'], 2)} | {f(M['window_above_idle_W'], 2)} |")
open(f"{W}/results/board_vs_plan{VAR}.md", "w").write("\n".join(md) + "\n")
json.dump(allm, open(f"{W}/results/board_runs{VAR}.json", "w"), indent=1)
print("\n".join(md))
