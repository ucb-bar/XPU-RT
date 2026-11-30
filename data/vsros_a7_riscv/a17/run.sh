#!/bin/bash
# A17: COCO mAP of the K1 int8 yolov8 IRs (a15_chunkfix/build/k1, A15 F1 fix) via the A11 pipeline (run_builds.py ir =
# bit-exact int8 walk, coco_eval.py); raw outputs deleted after scoring.
Y=/scratch2/dima/vsros_sweep/a11_yolo; B=/scratch2/dima/vsros_sweep/a15_chunkfix/build/k1; PY=/scratch2/dima/k3_rt/venv/bin/python
ANN=$Y/data/coco_val2017_500/annotations/instances_val2017.json
cd /scratch2/dima/vsros_sweep/a7_riscv/a17/coco_k1
for p in yolov8_nano:160 yolov8_nano_sc:128 yolov8_nano_se:192 yolov8_nano_sf:224 yolov8_nano_sh:320; do m=${p%:*}; S=${p#*:}
  (cd $Y/scripts && PYTHONPATH=/scratch2/dima/vsros_sweep/k3/modelblaster/src:/scratch2/dima/vsros_sweep/k3/modelblaster nice $PY -I run_builds.py $Y/out/x$S.npz /scratch2/dima/vsros_sweep/a7_riscv/a17/coco_k1/raw_${m}_k1int8.npz ir $B/$m/int8) | tail -1
  nice $PY -I $Y/scripts/coco_eval.py $ANN $Y/out/x$S.npz $S raw_${m}_k1int8.npz | sed "s/^/$m /"
  rm -f raw_${m}_k1int8.npz
done
