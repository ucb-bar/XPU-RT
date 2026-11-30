#!/bin/bash
cd /scratch2/dima/vsros_sweep/a7_riscv; Y=/scratch2/dima/vsros_sweep/a11_yolo
for j in $(cat arb/k1coco_jobs.txt); do while :; do /scratch2/sam/arbiter/bin/arbiter wait $j > /dev/null 2>&1; [ $? -ne 75 ] && break; done; done
venv/bin/python -c "
import numpy as np
Y=np.concatenate([np.fromfile(f'a17/coco_k1_arb/sh_qdq_c{c}.f16',np.float16).astype(np.float32).reshape(100,-1) for c in range(0,500,100)])
np.savez('a17/coco_k1_arb/raw_yolov8_nano_sh_qdq_s8.ep.k1.npz', y=Y, mode='k1 board (arbiter)', args='yolov8_nano_sh.qdq_s8.ep')"
/scratch2/dima/k3_rt/venv/bin/python -I $Y/scripts/coco_eval.py $Y/data/coco_val2017_500/annotations/instances_val2017.json $Y/out/x320.npz 320 a17/coco_k1_arb/raw_yolov8_nano_sh_qdq_s8.ep.k1.npz | sed "s/^/yolov8_nano_sh /"
echo K1SH_DONE
