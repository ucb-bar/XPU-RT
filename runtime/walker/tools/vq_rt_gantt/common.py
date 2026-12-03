"""vq-rt-gantt (2026-12-02): shared paths, models file and unit counts of the combined dynamic workload on the VENTUNO Q.

Models (all plans and numerics as validated by their own studies; board paths are read-only references):
  stu@H   DiffuseLoco ft3 2-pass student (vq-integ, Q513), hddpm, HTP_HOIST=1               NPU   50 Hz
  da2@H   Depth Anything V2 252x448 (vq-kern)              R0 / R2 depth                       NPU   10 Hz
  da2s@H  Depth Anything V2 154x266 (vq-light-percep)      R5 depth (light rung)               NPU
  clips@H CLIPSeg@160 p4 (vq-light-percep)                 R2 / R5 segmentation                NPU
  vipl@H  ViPlanner p13k W8A8 (vq-rt)                      planning from depth + seg           NPU
  sup@H   support-surface net, DINOv2-S, 224x308 RGB-D (loco-vision sups2, cpu_ops 0)          NPU   10 Hz (vegetation)
  q0@H, qh@H  Qwen2.5-1.5B parser W8A8 group plan g0 + head (vq-lang 5c84f735), fixed golden inputs. One parser call =
          q0 x 4 + qh: g0 (13.4 ms) runs in place of g1-g3 (13.4 / 14.0 / 13.3 ms by htp run) because one walker process's
          DSP address space does not hold the four 367 MB group arenas beside the perception set (fastrpc_mmap failed at
          ~2.7 GB, g10). A cost replay of the validated plans: the parse output is not consumed.            NPU   event
  grounding: one CLIPSeg@160 pass (clips@H; the CLIPSeg@352 arena, 638 MB, does not fit beside the parser either)
  mpc     gmpc v4m3 split form v4m3@S (GPU + A78C x4, Q541 opt-in split numerics)                 S     50 Hz (gap)
  map     elevation map emap 212x120 (vq-newcomp / vq-integ)                                       CPU   10 Hz
  vad     Silero VAD v6.2, 32 ms chunk per job (runtime/speech)                                   A55   always on
  asr     whisper.cpp tiny.en q8_0, audio ctx 750, CPU (the NPU encoder needs the missing whisper.cpp hook, C677)
"""
D = "/home/arduino/dima_vq_rt_gantt"
D1 = "/home/arduino/dima_vq_integ"
Q = "/home/arduino/dima_vq_rt_gantt/qwen"
W = "/scratch2/dima/vq_rt_gantt"
SPEECH = "/home/arduino/dima_vq_newcomp/speech/speech"
LV = "/home/arduino/dima_loco_vision/sups2_224x308"

# units = packed ops + 1 input glue (hrun); stu 1 + 2 x (184 + 2); gmpc / emap / vad / asr / warm: 1
UNITS = {"stu": 373, "da2": 311, "da2s": 311, "clips": 380, "clip": 432, "vipl": 51, "sup": 241,
         "q0": 178, "q1": 178, "q2": 178, "q3": 178, "qh": 22, "mpc": 1, "map": 1, "vad": 1, "asr": 1, "wg": 1, "wh": 1}

MODELS = f"""# vq-rt-gantt combined workload (2026-12-02): every plan as validated by its own study; env lines set the htp flags each
# plan was validated with (read at load / prepare)
env HTP_F16HMX=1 HTP_HOIST=1
model stu@H hddpm {D1}/m/ft3/pk {D1}/m/ft3/win_ft3_ddpm2.bin {D1}/m/ft3/sched_ft3_ddpm2.bin {D1}/m/ft3/temb.bin
env HTP_HOIST=
env HTP_SDPA_HMX=1 HTP_BMM_HMX=1
model da2@H hrun /home/arduino/dima_vq_kern/da2/pk /home/arduino/dima_vq_kern/da2/in1.bin
model da2s@H hrun /home/arduino/dima_vq_conc/plans/da2_154x266/pk /home/arduino/dima_vq_conc/plans/da2_154x266/in1.bin
model sup@H hrun {LV}/pk {LV}/in1.bin
env HTP_SDPA_HMX= HTP_BMM_HMX=
model clips@H hrun /home/arduino/dima_vq_light/clip160_p4/pk /home/arduino/dima_vq_light/clip160_p4/in1.bin
env HTP_F16HMX= HTP_Q8X=0x40805f3 HTP_Q8V=4024574959 HTP_Q8ARENA_CUTS=21
model vipl@H hrun /home/arduino/dima_vq_rt/models/vipl13/p13k /home/arduino/dima_vq_rt/models/vipl13/in1_k.bin
env HTP_Q8X= HTP_Q8V= HTP_Q8ARENA_CUTS= HTP_F16HMX=1
model q0@H hrun {Q}/g0 {Q}/g0_in1.bin
model qh@H hrun {Q}/head {Q}/head_in1.bin
model v4m3@S gmpc v4m3 1
model map emap {D1}/m/emap/frames_212x120.bin 101 0.04
model vad vad {SPEECH}/models/ggml-silero-v6.2.0.bin {SPEECH}/clips/stream_00_ljspeech.wav 0.5 -1
model asr asr {SPEECH}/models/ggml-tiny.en-q8_0.bin {SPEECH}/clips/cmd_00_ljspeech.wav 750
model wg@G warm 500
model wh@H warm 2000
"""
# gmpc v4m3 device config of the vq-integ2 mode runs (COSTV1, device variant, wide joint mapping)
GMPC_P = "17=0.10,18=0.27,63=1,64=40,65=0.02,66=1.0,31=-0.7,32=0.7,33=-0.3,34=2.4,35=-2.75,36=-0.95"
B4, L4, L5, NPU, GPU = [0, 1, 2, 3], [4], [5], [16], [18]
