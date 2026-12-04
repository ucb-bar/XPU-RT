#!/usr/bin/env python3
"""loco-compound phase 2: the walker models file of the compound workload (largest NPU arenas first: one walker process maps
at most ~2.4-2.7 GB of NPU arenas, and vq-rt-gantt-hs h02 loaded CLIPSeg@352 + the parser only largest-first) and the gate
table (every NPU model once per epoch, back to back on the NPU, whole jobs; --dump writes each model's last output).
Student = the perceptive DiffuseLoco dg5 ft3 2-pass plan 7a130e09 of vq-stairs-port (pst), as node / model stu@H.
  gen_gate.py OUTDIR -> OUTDIR/loco.models, OUTDIR/gate.txt"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import xw_table as xt  # noqa: E402

OUT = sys.argv[1]
G = "/home/arduino/dima_vq_rt_gantt"
D1 = "/home/arduino/dima_vq_integ"
ST = "/home/arduino/dima_vq_stairs"
SP = "/home/arduino/dima_vq_newcomp/speech/speech"
MODELS = f"""# loco-compound (2026-12-02, PRELIMINARY): the vq-rt-gantt / vq-power-budget models with flags as each plan was validated,
# CLIPSeg@352 (R0 segmentation + grounding), the perceptive student dg5 ft3 (vq-stairs-port, as stu@H), largest arenas first
env HTP_F16HMX=1
model clip@H hrun /home/arduino/dima_vq_kern_clip/clip/pk /home/arduino/dima_vq_kern_clip/clip/in1.bin
model qh@H hrun {G}/qwen/head {G}/qwen/head_in1.bin
model q0@H hrun {G}/qwen/g0 {G}/qwen/g0_in1.bin
env HTP_SDPA_HMX=1 HTP_BMM_HMX=1
model da2@H hrun /home/arduino/dima_vq_kern/da2/pk /home/arduino/dima_vq_kern/da2/in1.bin
model sup@H hrun /home/arduino/dima_loco_vision/sups2_224x308/pk /home/arduino/dima_loco_vision/sups2_224x308/in1.bin
env HTP_SDPA_HMX= HTP_BMM_HMX=
model clips@H hrun /home/arduino/dima_vq_light/clip160_p4/pk /home/arduino/dima_vq_light/clip160_p4/in1.bin
env HTP_F16HMX= HTP_Q8X=0x40805f3 HTP_Q8V=4024574959 HTP_Q8ARENA_CUTS=21
model vipl@H hrun /home/arduino/dima_vq_rt/models/vipl13/p13k /home/arduino/dima_vq_rt/models/vipl13/in1_k.bin
env HTP_Q8X= HTP_Q8V= HTP_Q8ARENA_CUTS= HTP_F16HMX=1 HTP_HOIST=1
model stu@H hddpm {ST}/plans/stu_dg5ft3/pk {ST}/up/pst/win.bin {ST}/up/pst/sched.bin {ST}/up/pst/temb.bin
env HTP_HOIST=
model v4m3@S gmpc v4m3 1
model v4m3@G gmpc v4m3 1
model map emap {D1}/m/emap/frames_212x120.bin 101 0.04
model vad vad {SP}/models/ggml-silero-v6.2.0.bin {SP}/clips/stream_00_ljspeech.wav 0.5 -1
model asr asr {SP}/models/ggml-tiny.en-q8_0.bin {SP}/clips/cmd_00_ljspeech.wav 750
model wg@G warm 500
model wh@H warm 2000
"""
UNITS = {"stu": 373, "da2": 311, "clips": 380, "clip": 432, "vipl": 51, "sup": 241, "q0": 178, "qh": 22}
os.makedirs(OUT, exist_ok=True)
open(f"{OUT}/loco.models", "w").write(MODELS)
names = ["stu", "da2", "clip", "clips", "vipl", "sup", "q0", "qh"]
ents, nodes = [], []
for i, n in enumerate(names):
    nodes.append((n, f"{n}@H", 0.0, 0.0))
    pr = [(i - 1, 0)] if i else [(len(names) - 1, 1)]
    ents.append(xt.Entry(id=i, node=n, inst=0, group=0, job=i, u0=0, u1=UNITS[n], start=float(i), dur=1.0, rem=1.0,
                         rel=0.0, dl=1e3, root=(i == 0), cpus=[16], preds=pr))
xt.write_table(f"{OUT}/gate.txt", 0.0, 4, 1, 0.0, nodes, len(names), ents,
               comment=f"loco-compound gate: {' '.join(names)} back to back on the NPU")
print("ok")
