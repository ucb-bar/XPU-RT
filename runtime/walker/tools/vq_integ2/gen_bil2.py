#!/usr/bin/env python3
"""vq-integ2 board-in-the-loop split tables: as vq-integ's gen_bil.py (ft3 student on the NPU at 50 Hz, emap at 10 Hz,
served gmpc plan job) with the plan job on the split form (GPU + A78C x4 team, entry on harts 0-3) and therefore the map
on A55 hart 4 instead of A78C hart 3 (the split's team holds 0-3 while it waits for a request). The old v3 / v4 GPU tables
(m2, m3v3, v4m3) are vq-integ's, copied unchanged."""
import sys
W = "/scratch2/dima/vq_integ2"
sys.path.insert(0, f"{W}/XPU-RT/runtime/walker/tools")
import xw_table as xt  # noqa: E402
D1 = "/home/arduino/dima_vq_integ"


def make(name, mpc, P, H, mpc_harts, map_hart):
    ents, nodes, jobs = [], [], 0
    spec = [("stu", "stu", 373, [16], 20.0), ("map", "map", 1, [map_hart], 100.0), ("mpc", mpc, 1, mpc_harts, P)]
    for node, model, u, harts, per in spec:
        nodes.append((node, model, per, per))
        k = int(round(H / per)); first = len(ents)
        for i in range(k):
            ents.append(xt.Entry(id=len(ents), node=node, inst=i, group=0, job=jobs, u0=0, u1=u, start=i * per + (1.0 if node == "mpc" else 0.0),
                                 dur=1.0, rem=1.0, rel=i * per, dl=i * per + per, root=True, cpus=harts,
                                 preds=[(len(ents) - 1, 0)] if i else []))
            jobs += 1
        ents[first].preds.append((first + k - 1, 1))
    xt.write_table(f"{W}/tabs/bil/{name}.table", H, 20000, 2, 0.0, nodes, jobs, ents, comment=f"vq-integ2 board-in-the-loop {name}")


make("v4m3s", "v4m3@S", 20.0, 100.0, [0, 1, 2, 3], 4)
make("n512s", "m3v3@S", 20.0, 100.0, [0, 1, 2, 3], 4)
head = f"""env HTP_F16HMX=1 HTP_HOIST=1
model stu@H hddpm {D1}/m/ft3/pk {D1}/m/ft3/win_ft3_ddpm2.bin {D1}/m/ft3/sched_ft3_ddpm2.bin {D1}/m/ft3/temb.bin
env HTP_HOIST=
model map emap {D1}/m/emap/frames_212x120.bin 101 0.04
"""
open(f"{W}/tabs/bil_v4s.models", "w").write("# vq-integ2 board-in-the-loop: ft3 student (NPU), emap (A55 hart 4), served gmpc split v4m3 (GPU + A78C x4, ng 128)\n" + head + "model v4m3@S gmpc v4m3 1 1 128\n")
open(f"{W}/tabs/bil_n512s.models", "w").write("# vq-integ2 board-in-the-loop: ft3 student (NPU), emap (A55 hart 4), served gmpc split N512 H25 D4 (GPU + A78C x4, ng 272)\n" + head + "model m3v3@S gmpc m3v3 1 1 272\n")
print("ok")
