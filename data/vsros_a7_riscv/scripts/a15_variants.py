#!/usr/bin/env python3
"""A15 vendor int8 recalibration: qdq_s8 / qdq_u8 exactly as make_variants.py (quantize_static QDQ, MinMax, int8
per-channel symmetric weights; s8 = symmetric int8 activations, u8 = ORT default uint8 asymmetric activations) but
calibrated on the network's 32-sample bank (<dir>/<m>.data.npz calib32). fp32 / fp16 are the A7 graphs (same weights;
fastdepth: the trained 224 graph exported by a15_fd.py, fp16 made here).
  a15_variants.py <a15 dir> <a7 onnx dir> <m> [...]"""
import os, shutil, sys
import numpy as np, onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static, CalibrationMethod
from onnxruntime.quantization.shape_inference import quant_pre_process
D, A = sys.argv[1], sys.argv[2]

class R(CalibrationDataReader):
    def __init__(s, xs): s.it = iter([{"input": x.astype(np.float32)} for x in xs])
    def get_next(s): return next(s.it, None)

for m in sys.argv[3:]:
    src = f"{D}/{m}.fp32.onnx"
    if not os.path.exists(src):
        for v in ("fp32", "fp16"): shutil.copy(f"{A}/{m}.{v}.onnx", f"{D}/{m}.{v}.onnx")
    elif not os.path.exists(f"{D}/{m}.fp16.onnx"):
        from onnxruntime.transformers.float16 import convert_float_to_float16
        onnx.save(convert_float_to_float16(onnx.load(src), keep_io_types=True), f"{D}/{m}.fp16.onnx")
    cal = list(np.load(f"{D}/{m}.data.npz")["calib32"])
    pre = f"{D}/{m}.pre.onnx"; quant_pre_process(src, pre, skip_symbolic_shape=True)
    for name, act, sym in (("qdq_s8", QuantType.QInt8, True), ("qdq_u8", QuantType.QUInt8, False)):
        quantize_static(pre, f"{D}/{m}.{name}.onnx", R(cal), quant_format=QuantFormat.QDQ, activation_type=act,
                        weight_type=QuantType.QInt8, per_channel=True, calibrate_method=CalibrationMethod.MinMax,
                        extra_options={"ActivationSymmetric": sym, "WeightSymmetric": True})
    os.remove(pre); print(m, "ok", flush=True)
