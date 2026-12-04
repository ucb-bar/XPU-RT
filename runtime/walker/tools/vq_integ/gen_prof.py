#!/usr/bin/env python3
"""vq-integ: in-walker profile tables for the optimised device builds missing a walker measurement (2026-12-02):
the adopted ft3 2-pass student on the NPU (hddpm, HTP_HOIST=1) and on the A78C / A55 (fp16 NEON --neon-h16 1, ddpm
form), and the fused GPU YOLOv8n (grun, AOCL_CNN=1, HM 1 / 0). Each: back-to-back chain (12 epochs, 2 warm) and
released at its period (student 20 ms, YOLO 100 ms: 60 / 25 epochs, 3 warm), single model per table.
Writes tabs/prof/*.txt and tabs/prof*.models; prints the run list."""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import sys
W = f"{STUDY_ROOT}/vq_integ"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))                  # runtime/walker/tools
import xw_table as xt  # noqa: E402
D = "/home/arduino/xpurt_vq_integ"
U = {"stu": 373, "yolog": 152}       # units: 1 + 2 x (184 ops + 2 glue); 1 + 151 ops
os.makedirs(f"{W}/tabs/prof", exist_ok=True)


def tab(name, node, model, harts, H=0.0, epochs=12, warm=2):
    e = xt.Entry(id=0, node=node, inst=0, group=0, job=0, u0=0, u1=U[node], start=0.0, dur=0.1, rem=0.1, rel=0.0,
                 dl=H if H else 1e3, root=True, cpus=harts, preds=[(0, 1)])
    xt.write_table(f"{W}/tabs/prof/{name}.txt", H, epochs, warm, 0.0, [(node, model, H, H if H else 0.0)], 1, [e],
                   comment=f"vq-integ profile {name}: {model} on harts {harts}, " + (f"released every {H} ms" if H else "back to back"))
    return f"tabs/prof/{name}.txt"


M = f"{D}/m"
open(f"{W}/tabs/prof_stu.models", "w").write(f"""# vq-integ: adopted ft3 2-pass student (Q513; ModelBlaster vq-newcomp 99207947 build_dlm_f16.sh, plan dedbfad7 / wblob 62327e90)
env HTP_F16HMX=1 HTP_HOIST=1
model stu@H hddpm {M}/ft3/pk {M}/ft3/win_ft3_ddpm2.bin {M}/ft3/sched_ft3_ddpm2.bin {M}/ft3/temb.bin
env HTP_HOIST=
model stu ddpm 1 0 {M}/ft3/pk {M}/ft3/win_ft3_ddpm2.bin {M}/ft3/sched_ft3_ddpm2.bin {M}/ft3/temb.bin
""")
for hm in (1, 0):
    open(f"{W}/tabs/prof_yolo_hm{hm}.models", "w").write(f"""# vq-integ: fused GPU YOLOv8n (vq-gpu-yolo, the forest_dog 192x320 export), AOCL_CNN_HM={hm}
env AOCL_CNN=1 AOCL_CNN_HM={hm}
model yolog@G grun {M}/yolo/pk {M}/yolo/in1.bin
""")
B = {"B1": [0], "B2": [0, 1], "B4": [0, 1, 2, 3], "L1": [4], "L2": [4, 5]}
stu = [tab(f"stu_{k}", "stu", "stu", h) for k, h in B.items()]
stu += [tab("stu_B4_p20", "stu", "stu", B["B4"], 20.0, 60, 3)]
stuh = [tab("stu_H1", "stu", "stu", [16]), tab("stu_H1_p20", "stu", "stu", [16], 20.0, 60, 3)]
yo = [tab("yolog_G1", "yolog", "yolog", [18], 0.0, 30, 3), tab("yolog_G1_p100", "yolog", "yolog", [18], 100.0, 25, 3)]
open(f"{W}/tabs/prof/list_stu.txt", "w").write(",".join(stu + stuh) + "\n")
open(f"{W}/tabs/prof/list_yolo.txt", "w").write(",".join(yo) + "\n")
print(",".join(stu + stuh)); print(",".join(yo))
