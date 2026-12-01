#!/bin/bash
# A15: COCO val2017 (first 500) mAP of the vendor yolov8 builds through the A11 pipeline (run_onnx.py on host ORT CPU EP,
# coco_eval.py), recalibrated int8 QDQ s8 / u8 and fp16 / fp32, every rung at its input size.
Y=/scratch2/dima/vsros_sweep/a11_yolo; PY=/scratch2/dima/vsros_sweep/a7_riscv/venv/bin/python; O=/scratch2/dima/vsros_sweep/a7_riscv/onnx_a15
ANN=$Y/data/coco_val2017_500/annotations/instances_val2017.json
for p in yolov8_nano:160 yolov8_nano_sc:128 yolov8_nano_se:192 yolov8_nano_sf:224 yolov8_nano_sh:320; do m=${p%:*}; S=${p#*:}
  for v in qdq_s8 qdq_u8 fp16 fp32; do
    [ -f raw_${m}_$v.npz ] || nice $PY -I $Y/scripts/run_onnx.py $Y/out/x$S.npz $O/$m.$v.onnx raw_${m}_$v.npz
  done
  nice /scratch2/dima/k3_rt/venv/bin/python -I $Y/scripts/coco_eval.py $ANN $Y/out/x$S.npz $S raw_${m}_qdq_s8.npz raw_${m}_qdq_u8.npz raw_${m}_fp16.npz raw_${m}_fp32.npz | sed "s/^/$m /"
done
