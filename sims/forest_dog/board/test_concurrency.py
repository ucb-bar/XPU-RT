"""Concurrency check of vqserve v2 through vip_board: per held-out frame, seg + depth + YOLO run (a) one after another,
(b) as one concurrent group. Reports per-model exec ms in each mode, the group's wall time on the board clock against
the sequential sum, and whether the concurrent outputs are identical to the sequential ones."""
import os, sys, json, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "harness"))
import vip_board as VB
torch.set_grad_enabled(False)
z = np.load(os.path.join(os.environ["VQ_DATA"], "models", "frames.npz")); EV = torch.from_numpy(z["ev"])
B = VB.BoardClient(os.environ["BOARD_CMD"])
cs, dp, yo = VB.BoardClipSeg(B, "p3", dev="cpu"), VB.BoardDAV2(B, dev="cpu"), VB.BoardDetector(B, os.environ["YOLO_WEIGHTS"], 320)
S = dict(seq_sum=[], par=[], seq={k: [] for k in "sdy"}, con={k: [] for k in "sdy"}, same=[])
for i in range(len(EV)):
    x = EV[i:i + 1]; reqs = [o.request(x) for o in (cs, dp, yo)]
    seq = [B.run_group([r])[0] for r in reqs]
    con = B.run_group(reqs)
    S["seq_sum"].append(sum(r[1] for r in seq)); S["par"].append(max(r[3] for r in con) - min(r[2] for r in con))
    for k, a, b in zip("sdy", seq, con): S["seq"][k].append(a[1]); S["con"][k].append(b[1])
    S["same"].append(all(np.array_equal(u, v) for a, b in zip(seq, con) for u, v in zip(a[0], b[0])))
md = lambda v: round(float(np.median(v)), 2)
print(json.dumps(dict(frames=len(EV), outputs_identical_concurrent_vs_sequential=all(S["same"]),
    sequential_exec_ms={"seg": md(S["seq"]["s"]), "dep": md(S["seq"]["d"]), "yolo": md(S["seq"]["y"])},
    concurrent_exec_ms={"seg": md(S["con"]["s"]), "dep": md(S["con"]["d"]), "yolo": md(S["con"]["y"])},
    sequential_sum_ms=md(S["seq_sum"]), concurrent_group_wall_ms=md(S["par"]),
    speedup=round(float(np.median(S["seq_sum"]) / np.median(S["par"])), 3)), indent=1))

# then the end-to-end accuracy check (test_board.py) on the same session, through the new cached / grouped client path
VB.BoardClient = lambda *a, **k: B
import runpy; runpy.run_path(os.path.join(HERE, "test_board.py"), run_name="__main__")
