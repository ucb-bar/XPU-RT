#!/bin/bash
# A17 COCO mAP of the vendor yolov8 EP builds (board outputs, A11 coco_eval.py)
Y=/scratch2/dima/vsros_sweep/a11_yolo; V=/scratch2/dima/vsros_sweep/a7_riscv/a17/vout; cd /scratch2/dima/vsros_sweep/a7_riscv/a17/coco
ANN=$Y/data/coco_val2017_500/annotations/instances_val2017.json
for p in yolov8_nano:160 yolov8_nano_sc:128 yolov8_nano_se:192 yolov8_nano_sf:224 yolov8_nano_sh:320; do m=${p%:*}; S=${p#*:}
  for v in fp16 qdq_s8; do /scratch2/dima/k3_rt/venv/bin/python -c "import numpy as np; np.savez('raw_${m}_$v.ep.npz', y=np.load('$V/$m.$v.ep.npy'), mode='board', args='$m.$v.ep')"; done
  nice /scratch2/dima/k3_rt/venv/bin/python -I $Y/scripts/coco_eval.py $ANN $Y/out/x$S.npz $S raw_${m}_fp16.ep.npz raw_${m}_qdq_s8.ep.npz | sed "s/^/$m /"
done
