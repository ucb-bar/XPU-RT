"""vq-rt-gantt-hs (2026-12-02): shared paths, models file and unit counts of the HIGH-RATE combined dynamic workload on the
VENTUNO Q (QCS8275). Same plans and numerics as vq-rt-gantt (tools/vq_rt_gantt/common.py) plus the R0 rung's CLIPSeg@352
and the 9-layout trained support decoder:
  stu@H   DiffuseLoco ft3 2-pass student (hddpm, HTP_HOIST=1)                                NPU 50 Hz
  da2@H   Depth Anything V2 252x448 (R0 / R2 depth)                                          NPU
  da2s@H  Depth Anything V2 154x266 (R5 depth, the light rung during the parse)              NPU
  clip@H  CLIPSeg@352 (R0 segmentation; also the grounding pass of the command)              NPU
  clips@H CLIPSeg@160 p4 (R2 / R5 segmentation)                                              NPU
  vipl@H  ViPlanner p13k W8A8                                                                 NPU
  sup@H   support net, DINOv2-S, 9-layout trained IPM decoder supf_s_224x308 (loco-vision; 5 CPU ops)  NPU 10 Hz
  q0@H, qh@H  Qwen2.5-1.5B parser cost replay (g0 x 4 + head per call; vq-rt-gantt C766a)    NPU event
  v4m3@S  sampling MPC v4m3, CPU+GPU split (A78C x4 + GPU, Q541 opt-in numerics)              S 50 Hz (gap)
  map     elevation map 212x120 (A55 5), vad Silero v6.2 (A55 4), asr whisper tiny.en (A78C x4, SCHED_OTHER)
SUP=sups2 switches the support net to the sups2_224x308 plan (labelled) if supf_s does not load in the walker."""
import os
D = "/home/arduino/dima_vq_rt_gantt"          # vq-rt-gantt board dir: walker g2, htp + skel, Qwen plans (reused in place)
DH = D + "/hs"                                # this study's board subdir (tables, models, traces)
D1 = "/home/arduino/dima_vq_integ"
Q = D + "/qwen"
W = "/scratch2/dima/vq_rt_gantt/hs"           # garden work dir
OUT = "/scratch2/dima/vq_rt_gantt/out_hs"
SPEECH = "/home/arduino/dima_vq_newcomp/speech/speech"
LVD = "/home/arduino/dima_loco_vision"
SUP = os.environ.get("SUP", "supf")
LV = f"{LVD}/supf_s_224x308" if SUP == "supf" else f"{LVD}/sups2_224x308"
SUP_LABEL = "DINOv2-S support net, 9-layout trained decoder (supf_s_224x308)" if SUP == "supf" else \
    "DINOv2-S support net (sups2_224x308; supf_s did not load)"

# units = packed ops + 1 input glue (hrun); stu 1 + 2 x (184 + 2)
UNITS = {"stu": 373, "da2": 311, "da2s": 311, "clips": 380, "clip": 432, "vipl": 51, "sup": 248 if SUP == "supf" else 241,
         "q0": 178, "qh": 22, "mpc": 1, "map": 1, "vad": 1, "asr": 1}


def models(with_da2s=True):
    """largest NPU arenas first (CLIPSeg@352 638 MB, parser head 448 MB, g0 367 MB): in h01 the head's 448 MB mapping failed
    after 1.8 GB of smaller arenas (fastrpc_mmap). The env lines give each plan its validated htp flags; the state left
    after the last NPU model (F16HMX=1, the rest cleared) is the same as in vq-rt-gantt's rt.models."""
    L = ["# vq-rt-gantt-hs combined workload (2026-12-02): every plan as validated by its own study; env lines set the htp flags",
         "env HTP_F16HMX=1",
         "model clip@H hrun /home/arduino/dima_vq_kern_clip/clip/pk /home/arduino/dima_vq_kern_clip/clip/in1.bin",
         f"model qh@H hrun {Q}/head {Q}/head_in1.bin",
         f"model q0@H hrun {Q}/g0 {Q}/g0_in1.bin",
         "env HTP_SDPA_HMX=1 HTP_BMM_HMX=1",
         "model da2@H hrun /home/arduino/dima_vq_kern/da2/pk /home/arduino/dima_vq_kern/da2/in1.bin"]
    if with_da2s:
        L.append("model da2s@H hrun /home/arduino/dima_vq_conc/plans/da2_154x266/pk /home/arduino/dima_vq_conc/plans/da2_154x266/in1.bin")
    L += [f"model sup@H hrun {LV}/pk {LV}/in1.bin",
          "env HTP_SDPA_HMX= HTP_BMM_HMX=",
          "model clips@H hrun /home/arduino/dima_vq_light/clip160_p4/pk /home/arduino/dima_vq_light/clip160_p4/in1.bin",
          "env HTP_F16HMX= HTP_Q8X=0x40805f3 HTP_Q8V=4024574959 HTP_Q8ARENA_CUTS=21",
          "model vipl@H hrun /home/arduino/dima_vq_rt/models/vipl13/p13k /home/arduino/dima_vq_rt/models/vipl13/in1_k.bin",
          "env HTP_Q8X= HTP_Q8V= HTP_Q8ARENA_CUTS= HTP_F16HMX=1 HTP_HOIST=1",
          f"model stu@H hddpm {D1}/m/ft3/pk {D1}/m/ft3/win_ft3_ddpm2.bin {D1}/m/ft3/sched_ft3_ddpm2.bin {D1}/m/ft3/temb.bin",
          "env HTP_HOIST=",
          "model v4m3@S gmpc v4m3 1",
          f"model map emap {D1}/m/emap/frames_212x120.bin 101 0.04",
          f"model vad vad {SPEECH}/models/ggml-silero-v6.2.0.bin {SPEECH}/clips/stream_00_ljspeech.wav 0.5 -1",
          f"model asr asr {SPEECH}/models/ggml-tiny.en-q8_0.bin {SPEECH}/clips/cmd_00_ljspeech.wav 750",
          "model wg@G warm 500", "model wh@H warm 2000"]
    # Q566 shed classes (xpurt-cap-shed walker; 0 protected, higher shed first): the student and the MPC (gmpc) are 0 by
    # model type; navigation and VAD 1; support net and map 2; parser 3 (an event: shed last-resort, reported)
    L += ["shed stu 0", "shed da2 1", "shed da2s 1", "shed clip 1", "shed clips 1", "shed vipl 1", "shed vad 1",
          "shed sup 2", "shed map 2", "shed q0 3", "shed qh 3", "shed asr 3"]
    # events (DESIGN.md 2.3c): the command's parser calls and grounding pass (table nodes q, qh, gnd; the asr model is
    # event work by kind): never shed, carried across tables, explicit failure after the per-command deadline
    L += ["event q qh gnd"]
    return "\n".join(L) + "\n"


GMPC_P = "17=0.10,18=0.27,63=1,64=40,65=0.02,66=1.0,31=-0.7,32=0.7,33=-0.3,34=2.4,35=-2.75,36=-0.95"
B4, NPU = [0, 1, 2, 3], [16]
VAD_CPU, MAP_CPU = [4], [5]
