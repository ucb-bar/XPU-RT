"""whisper-npu (2026-12-03): the Whisper tiny.en encoder on the VENTUNO Q NPU inside the real speech pipeline (C677).
whisper.cpp (runtime/speech, patched with patches/whisper_external_encoder.patch) computes the log-mel and decodes; the
encoder (conv stem + 4 transformer layers, T = 750 frames = whisper.cpp's audio_ctx 750 of the CPU path) runs as the
ModelBlaster fp16 plan (vq-newcomp models/whisper_tiny_enc.py, MB_WENC_CONV=lin, build t750l: 79 ops, all on the NPU).
Walker forms (xw_interp.c): `model asr asrn WHISPER.bin UTT.wav 750` (unit 0 = mel + encoder input window, unit 1 =
decode through the hook) and `model wenc@H wenc PLAN asr` (the plan, input = the asrn window, output -> the decode).
Shared board / garden paths."""
DW = "/home/arduino/dima_whisper_npu"            # this study's board dir (speech build, walker, tables, traces)
D = "/home/arduino/dima_vq_rt_gantt"             # vq-rt-gantt board dir: htp + skel (walker stack), Qwen plans (in place)
DH = D + "/hs"
D1 = "/home/arduino/dima_vq_integ"
D2 = "/home/arduino/dima_vq_integ2"
SPEECH = "/home/arduino/dima_vq_newcomp/speech/speech"
WENC = "/home/arduino/dima_vq_newcomp/wenc/up/t750l/pk"   # vq-newcomp plan (md5 plan 09973ed1, wblob ee289737, cblob 90f2c724)
W = "/scratch2/dima/whisper_npu"                 # garden work dir
T_ENC = 750
WENC_UNITS = 81                                  # input glue + 79 ops + output glue
NPU = [16]
GMPC_P = "17=0.10,18=0.27,63=1,64=40,65=0.02,66=1.0,31=-0.7,32=0.7,33=-0.3,34=2.4,35=-2.75,36=-0.95"


def speech_lines(asr_name="asr"):
    """the NPU-encoder ASR: asrn + wenc (f16 HMX flags as vq-newcomp's wenc.sh), both event work, shed class 3 (never shed:
    event work)"""
    return ["env HTP_F16HMX=1 HTP_SDPA_HMX=1 HTP_BMM_HMX=1",
            f"model {asr_name} asrn {SPEECH}/models/ggml-tiny.en-q8_0.bin {SPEECH}/clips/cmd_00_ljspeech.wav {T_ENC}",
            f"model wenc@H wenc {WENC} {asr_name}",
            "env HTP_SDPA_HMX= HTP_BMM_HMX="]
