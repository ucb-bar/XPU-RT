#!/usr/bin/env python3
"""PREDECLARE A7: candidate model builds from <m>.fp32.onnx (host, onnxruntime.quantization).

  make_variants.py <onnx dir> <model> [...]

  fp16      : onnxconverter-style float16 conversion, fp32 I/O kept (Cast at the boundary)
  qdq_s8    : quantize_static QDQ, int8 activations symmetric per-tensor (MinMax), int8 weights per-channel symmetric
  qdq_u8    : quantize_static QDQ, ORT defaults: uint8 asymmetric activations (MinMax), int8 per-channel weights
Calibration data: exactly the ModelBlaster build's calibration input (<m>.data.npz 'calib', 1 sample).
"""
import json, os, sys
import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType, quantize_static,
                                      CalibrationMethod)
from onnxruntime.quantization.shape_inference import quant_pre_process

D = sys.argv[1]


class Reader(CalibrationDataReader):
    def __init__(self, xs): self.it = iter([{"input": x} for x in xs])
    def get_next(self): return next(self.it, None)


for m in sys.argv[2:]:
    src = f"{D}/{m}.fp32.onnx"; z = np.load(f"{D}/{m}.data.npz")
    calib = [z["calib"].astype(np.float32)]
    pre = f"{D}/{m}.pre.onnx"
    quant_pre_process(src, pre, skip_symbolic_shape=True)
    rec = {}
    for name, act, sym in (("qdq_s8", QuantType.QInt8, True), ("qdq_u8", QuantType.QUInt8, False)):
        out = f"{D}/{m}.{name}.onnx"
        try:
            quantize_static(pre, out, Reader(calib), quant_format=QuantFormat.QDQ, activation_type=act,
                            weight_type=QuantType.QInt8, per_channel=True, calibrate_method=CalibrationMethod.MinMax,
                            extra_options={"ActivationSymmetric": sym, "WeightSymmetric": True})
            rec[name] = "ok"
        except Exception as e:
            rec[name] = f"FAILED {type(e).__name__}: {e}"
    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16
        mo = onnx.load(src)
        m16 = convert_float_to_float16(mo, keep_io_types=True)
        onnx.save(m16, f"{D}/{m}.fp16.onnx"); rec["fp16"] = "ok"
    except Exception as e:
        rec["fp16"] = f"FAILED {type(e).__name__}: {e}"
    os.remove(pre)
    json.dump(rec, open(f"{D}/{m}.variants.json", "w"))
    print(m, rec, flush=True)
