#!/bin/bash
# K1 COCO runs for the vendor yolov8 candidates (qdq_s8 EP: the fastest build on the K1) then scoring (A11 coco_eval).
cd /scratch2/dima/vsros_sweep/a7_riscv; Y=/scratch2/dima/vsros_sweep/a11_yolo; ANN=$Y/data/coco_val2017_500/annotations/instances_val2017.json
for p in yolov8_nano_sc:128 yolov8_nano:160 yolov8_nano_se:192 yolov8_nano_sf:224 yolov8_nano_sh:320; do m=${p%:*}; S=${p#*:}
  venv/bin/python scripts/k1_coco.py $m qdq_s8 ep $S || continue
  nice /scratch2/dima/k3_rt/venv/bin/python -I $Y/scripts/coco_eval.py $ANN $Y/out/x$S.npz $S a17/coco_k1/raw_${m}_qdq_s8.ep.k1.npz | sed "s/^/$m /"
  rm -f a17/coco_k1/raw_${m}_qdq_s8.ep.k1.npz
done
echo K1COCO_DONE
