#!/usr/bin/env python3
"""vq-integ board-in-the-loop tables: scenario-1 co-runners (ft3 student on the NPU at 50 Hz, emap on A78C hart 3 at
10 Hz) + the served gmpc plan job on the GPU at the mode's replan period (M2: 20 ms, M3 v3: 40 ms); 100 / 200 ms
hyper period, many epochs (the session ends when the host disconnects)."""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import sys
W = f"{STUDY_ROOT}/vq_integ"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "walker", "tools"))
import xw_table as xt  # noqa: E402


def make(name, mpc, P, H):
    ents, nodes, jobs = [], [], 0
    spec = [("stu", "stu", 373, [16], 20.0), ("map", "map", 1, [3], 100.0), ("mpc", mpc, 1, [18], P)]
    for node, model, u, harts, per in spec:
        nodes.append((node, model, per, per))
        k = int(round(H / per)); first = len(ents)
        for i in range(k):
            ents.append(xt.Entry(id=len(ents), node=node, inst=i, group=0, job=jobs, u0=0, u1=u, start=i * per + (1.0 if node == "mpc" else 0.0),
                                 dur=1.0, rem=1.0, rel=i * per, dl=i * per + per, root=True, cpus=harts,
                                 preds=[(len(ents) - 1, 0)] if i else []))
            jobs += 1
        ents[first].preds.append((first + k - 1, 1))
    xt.write_table(f"{W}/tabs/bil/{name}.table", H, 20000, 2, 0.0, nodes, jobs, ents, comment=f"vq-integ board-in-the-loop {name}")


os.makedirs(f"{W}/tabs/bil", exist_ok=True)
make("m2", "m2", 20.0, 100.0)
make("m3v3", "m3v3", 40.0, 200.0)
open(f"{W}/tabs/bil.models", "w").write("""# vq-integ board-in-the-loop: ft3 student (NPU), emap (A78C), served gmpc (GPU)
env HTP_F16HMX=1 HTP_HOIST=1
model stu@H hddpm /home/arduino/xpurt_vq_integ/m/ft3/pk /home/arduino/xpurt_vq_integ/m/ft3/win_ft3_ddpm2.bin /home/arduino/xpurt_vq_integ/m/ft3/sched_ft3_ddpm2.bin /home/arduino/xpurt_vq_integ/m/ft3/temb.bin
env HTP_HOIST=
model map emap /home/arduino/xpurt_vq_integ/m/emap/frames_212x120.bin 101 0.04
model m2@G gmpc m2 1
model m3v3@G gmpc m3v3 1
""")
print("ok")
