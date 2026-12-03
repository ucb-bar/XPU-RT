#!/usr/bin/env python3
"""vq-stairs-port (2026-12-02): walker models file and in-walker profile tables for the perceptive Go1 stairs policies on
the VENTUNO Q, beside the blind ft3 student. Walker forms (no new model kind: the existing forms take the new plans):
  bst@H  hddpm  blind ft3 2-pass DiffuseLoco student (vq-newcomp plan dedbfad7 / wblob 62327e90), HTP_HOIST=1
  pst@H  hddpm  perceptive dg5 ft3 2-pass student (obs 8 x 232; ModelBlaster vq-stairs-port dlm_onnx plan 7a130e09 /
                wblob a9f252a4), HTP_HOIST=1
  tea@H  hrun   perceptive PPO teacher it1250 MLP (232-512-256-128-12 ELU; fp16 plan TEA_PLAN), HTP_ELU per TEA_ELU
  tea    run    the same fp16 plan on the CPU kinds (B = A78C hart 0..3, L = A55 hart 4..5); run the walker with
                --neon-h16 1 (fp16 FMLA; an `env NEON_H16=1` line does not reach the run kind, which prepares lazily on
                its first job, after later env lines)
  map    emap   elevation map 212x120 frames, 101^2 @ 4 cm (vq-newcomp runtime/emap), one A78C
Profile tables: each model alone, back to back (12 epochs, 2 warm) and released at its period (student / teacher 20 ms:
60 epochs, 3 warm; map 100 ms: 30 epochs). Writes W/tabs/stairs.models, W/tabs/prof/*.txt, W/tabs/prof/list.txt.
  gen_prof.py TEA_PLAN TEA_ELU      (TEA_PLAN relative to the board's plans/, e.g. tea_it1250_fold/pk)"""
import os
import sys
W = "/scratch2/dima/vq_stairs_port"
sys.path.insert(0, f"{W}/xpurt/runtime/walker/tools")
import xw_table as xt  # noqa: E402
D = "/home/arduino/dima_vq_stairs"
TP, TELU = sys.argv[1], sys.argv[2]
# units: hddpm 1 + 2 x (184 ops + 2 glue) = 373; hrun / run: 1 + ops of the teacher's fp16 plan
NOPS = {"tea_it1250": 11, "tea_it1250_mul": 11, "tea_it1250_fold": 9}
U = {"bst": 373, "pst": 373, "tea": 1 + NOPS[TP.split("/")[0]], "map": 1}
os.makedirs(f"{W}/tabs/prof", exist_ok=True)


def tab(name, node, harts, H=0.0, epochs=12, warm=2):
    e = xt.Entry(id=0, node=node, inst=0, group=0, job=0, u0=0, u1=U[node], start=0.0, dur=0.1, rem=0.1, rel=0.0,
                 dl=H if H else 1e3, root=True, cpus=harts, preds=[(0, 1)])
    xt.write_table(f"{W}/tabs/prof/{name}.txt", H, epochs, warm, 0.0, [(node, node, H, H if H else 0.0)], 1, [e],
                   comment=f"vq-stairs-port profile {name}: {node} on harts {harts}, " + (f"released every {H} ms" if H else "back to back"))
    return f"tabs/prof/{name}.txt"


open(f"{W}/tabs/stairs.models", "w").write(f"""# vq-stairs-port: blind ft3 student, perceptive dg5 ft3 student, perceptive teacher it1250 (NPU / CPU), elevation map
env HTP_F16HMX=1 HTP_HOIST=1
model bst@H hddpm {D}/up/bft3/pk {D}/up/bft3/win.bin {D}/up/bft3/sched.bin {D}/up/bft3/temb.bin
model pst@H hddpm {D}/plans/stu_dg5ft3/pk {D}/up/pst/win.bin {D}/up/pst/sched.bin {D}/up/pst/temb.bin
env HTP_HOIST= HTP_ELU={TELU}
model tea@H hrun {D}/plans/{TP} {D}/up/tea/in1.bin
env HTP_ELU=
model tea run 0 0 {D}/plans/{TP} {D}/up/tea/in1.bin
model map emap {D}/up/emap/frames_212x120.bin 101 0.04
""")
L = []
for n in ("bst", "pst"):
    L += [tab(f"{n}_H1", n, [16]), tab(f"{n}_H1_p20", n, [16], 20.0, 60, 3)]
for k, h in (("H1", [16]), ("B1", [0]), ("B4", [0, 1, 2, 3]), ("L1", [4])):
    L += [tab(f"tea_{k}", "tea", h, 0.0, 30, 3), tab(f"tea_{k}_p20", "tea", h, 20.0, 60, 3)]
L += [tab("map_B1_p100", "map", [3], 100.0, 30, 3)]
open(f"{W}/tabs/prof/list.txt", "w").write(",".join(L) + "\n")
open(f"{W}/tabs/prof/list_teacpu.txt", "w").write(",".join(x for x in L if "tea_B" in x or "tea_L" in x) + "\n")
json_units = {"tea@H": U["tea"], "tea": U["tea"]}
open(f"{W}/tabs/prof/units.json", "w").write(__import__("json").dumps(json_units))
print(len(L), "tables:", ",".join(L))
