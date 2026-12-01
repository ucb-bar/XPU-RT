#!/usr/bin/env python3
"""A7 legged candidate builds: fp16 (fp32 I/O kept) and int8 QDQ (quantize_static, int8 symmetric per-tensor
activations MinMax, int8 per-channel weights) per graph. Calibration inputs:
  vipl  cal0..7.npz (the deployed build's 8 calibration frames, k3_stacks/work/vipl)
  dlm   dlm_student.get_calibration_samples(8) (the build's calibration windows; 8 x 10 denoising-step inputs)
  svla  the 8 calibration observations of the deployed build (smolvla_gate results/i8/w/cal), intermediate inputs
        of prefix / step from the fp32 ONNX graphs
  clip, da2: the build's calibration frames (MB_CLIPSEG_IMAGES / MB_DA2_IMAGES frames 0..7) are not on garden any more;
        calibrated on the deployed input (in15) instead (logged)"""
import glob, os, sys
import numpy as np, onnx, onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static, CalibrationMethod
from onnxruntime.quantization.shape_inference import quant_pre_process
O = sys.argv[1]; which = sys.argv[2:]

class R(CalibrationDataReader):
    def __init__(s, feeds): s.it = iter(feeds)
    def get_next(s): return next(s.it, None)

def fp16(name):
    from onnxruntime.transformers.float16 import convert_float_to_float16
    if os.path.exists(f"{O}/{name}.fp16.onnx"): return
    m = onnx.load(f"{O}/{name}.fp32.onnx")
    m16 = convert_float_to_float16(m, keep_io_types=True)
    onnx.save(m16, f"{O}/{name}.fp16.onnx", save_as_external_data=m16.ByteSize() > 1.9e9)
    print(name, "fp16 ok", flush=True)

def int8(name, feeds):
    out = f"{O}/{name}.qdq_s8.onnx"
    if os.path.exists(out): return
    src = f"{O}/{name}.fp32.onnx"; pre = f"{O}/{name}.pre.onnx"
    try:
        quant_pre_process(src, pre, skip_symbolic_shape=True)
    except Exception as e:
        print(name, "pre_process skipped", type(e).__name__, flush=True); pre = src
    try:
        quantize_static(pre, out, R(feeds), quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8,
                        weight_type=QuantType.QInt8, per_channel=True, calibrate_method=CalibrationMethod.MinMax,
                        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True},
                        use_external_data_format=os.path.getsize(src) > 1.5e9)
        print(name, "int8 ok", flush=True)
    except Exception as e:
        print(name, "int8 FAILED", type(e).__name__, str(e)[:300], flush=True)
    if pre != src and os.path.exists(pre): os.remove(pre)

D = "/scratch2/dima/vsros_sweep/a7_riscv/legged/data"
for w in which:
    if w in ("vipl", "viplx"):
        fp16(w)
        feeds = []
        for i in range(8):
            z = np.load(f"/scratch2/dima/k3_stacks/work/vipl/cal{i}.npz"); feeds.append({k: z[k].astype(np.float32) for k in ("depth", "sem", "goal")})
        int8(w, feeds)
    elif w == "dlm":
        fp16("dlm")
        from modelblaster.models import dlm_student as M
        feeds = [{"x": x.numpy(), "temb": t.numpy(), "cond": c.numpy()} for x, t, c in M.get_calibration_samples(8)]
        int8("dlm", feeds)
    elif w == "clip":
        fp16("clip"); int8("clip", [{"pixel_values": np.load(f"{D}/clip.acc_in.npy")}])
    elif w == "da2":
        fp16("da2"); int8("da2", [{"image": np.load(f"{D}/da2.acc_in.npy")[0:1]}])
    elif w == "svla":
        for p in ("vision", "prefix", "step"): fp16(f"svla_{p}")
        import torch
        cal = sorted(glob.glob("/scratch2/dima/smolvla_gate/results/i8/w/cal/*.pt"))
        obs = [torch.load(f, weights_only=False) for f in cal]
        sv = ort.InferenceSession(f"{O}/svla_vision.fp32.onnx", providers=["CPUExecutionProvider"])
        sp = ort.InferenceSession(f"{O}/svla_prefix.fp32.onnx", providers=["CPUExecutionProvider"])
        ss = ort.InferenceSession(f"{O}/svla_step.fp32.onnx", providers=["CPUExecutionProvider"])
        temb = np.fromfile(f"{O}/svla_temb.bin", np.float32).reshape(5, 1, -1)
        fv, fp, fs = [], [], []
        for o in obs:
            L = 6
            lang = o["lang"].float().numpy()
            if lang.shape[1] != L: lang = lang[:, :L] if lang.shape[1] > L else np.pad(lang, ((0, 0), (0, L - lang.shape[1]), (0, 0)))
            pix = o["pixels"].float().numpy(); st = o["state"].float().numpy(); x = o["noise"].float().numpy()
            fv.append({"pixels": pix}); img = sv.run(None, fv[-1])[0]
            fp.append({"img_emb": img, "lang_emb": lang, "state": st}); kv = sp.run(None, fp[-1])[0]
            for s in range(5):
                fs.append({"kv": kv, "x_t": x, "time_emb": temb[s]}); v = ss.run(None, fs[-1])[0]; x = x - 0.2 * v
        del sv, sp, ss
        int8("svla_vision", fv); int8("svla_prefix", fp); int8("svla_step", fs)
