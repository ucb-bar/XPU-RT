#!/usr/bin/env python3
"""vq-integ scenario-1 in-walker profiles: gmpc m1 / m2 / m3 on the GPU (hart 18) and on the A78C x4 team (NEON), each
released at its mode rate (m1 100 ms, m2 20 ms, m3 40 ms) and back to back; emap (212x120 frames, 101^2 @ 4 cm) on one
A78C (hart 3) at 100 / 200 ms and on the GPU at 100 ms. One single-node table each."""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import sys
W = f"{STUDY_ROOT}/vq_integ"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))                  # runtime/walker/tools
import xw_table as xt  # noqa: E402
D = "/home/arduino/xpurt_vq_integ"


def tab(name, node, harts, H, epochs, warm=3):
    e = xt.Entry(id=0, node=node, inst=0, group=0, job=0, u0=0, u1=1, start=0.0, dur=0.1, rem=0.1, rel=0.0,
                 dl=H if H else 1e3, root=True, cpus=harts, preds=[(0, 1)])
    xt.write_table(f"{W}/tabs/prof/{name}.txt", H, epochs, warm, 0.0, [(node, node, H, H if H else 0.0)], 1, [e],
                   comment=f"vq-integ s1 profile {name}")
    return f"tabs/prof/{name}.txt"


open(f"{W}/tabs/s1.models", "w").write(f"""# vq-integ scenario 1 (hybrid locomotion) models: ft3 student, gmpc modes (GPU / NEON), emap, warm units
env HTP_F16HMX=1 HTP_HOIST=1
model stu@H hddpm {D}/m/ft3/pk {D}/m/ft3/win_ft3_ddpm2.bin {D}/m/ft3/sched_ft3_ddpm2.bin {D}/m/ft3/temb.bin
env HTP_HOIST=
model m1@G gmpc m1 1
model m1 gmpc m1 1
model m2@G gmpc m2 1
model m2 gmpc m2 1
model m3@G gmpc m3 1
model m3 gmpc m3 1
model map emap {D}/m/emap/frames_212x120.bin 101 0.04
model map@G emap {D}/m/emap/frames_212x120.bin 101 0.04
model wg@G warm 500
model wh@H warm 2000
model wc warm 500
""")
B4 = [0, 1, 2, 3]
L = []
for m, P in (("m1", 100.0), ("m2", 20.0), ("m3", 40.0)):
    n = {"m1": 20, "m2": 60, "m3": 40}[m]
    L += [tab(f"s1_{m}_G_b2b", m, [18], 0.0, 15), tab(f"s1_{m}_G_p", m, [18], P, n),
          tab(f"s1_{m}_B4_b2b", m, B4, 0.0, 15), tab(f"s1_{m}_B4_p", m, B4, P, n)]
L += [tab("s1_map_B1_p100", "map", [3], 100.0, 30), tab("s1_map_B1_p200", "map", [3], 200.0, 20),
      tab("s1_map_G_p100", "map", [18], 100.0, 30), tab("s1_map_B1_b2b", "map", [3], 0.0, 40)]
open(f"{W}/tabs/prof/list_s1.txt", "w").write(",".join(L) + "\n")
print(len(L), "tables")
