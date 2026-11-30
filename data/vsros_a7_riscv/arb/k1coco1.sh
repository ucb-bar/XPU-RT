#!/bin/bash
# A7 K1 arbiter job: yolov8_nano_sh qdq_s8 EP on 100 COCO images (chunk C0), float16 outputs fetched in md5-checked parts.
set -uo pipefail
A=/scratch2/dima/vsros_sweep/a7_riscv; R=/root/dima_vsros_a7_k1; S="$ARBITER_SSH"; C0=$1; n=sh_qdq_c$C0
source $A/arb/jobs/k1fetch.sh
$S "cat > $R/a17in/$n.in" < $A/a17/coco_k1_arb/sh_in_c$C0.bin
$S "cd $R/onnx && timeout 300 ../board/a7bench_c yolov8_nano_sh.qdq_s8.onnx ep k1 ../a17in/$n.in 100 yolov8_nano_sh.calib.bin ../res/$n.out | tail -1 && rm -f ../a17in/$n.in && cd ../res && python3 -c \"import numpy as np; np.fromfile('$n.out', np.float32).astype(np.float16).tofile('$n.f16')\" && rm -f $n.out"
k1fetch $R/res/$n.f16 $A/a17/coco_k1_arb/$n.f16 && { $S "rm -f $R/res/$n.f16"; echo "JOBRC $n rc=0"; exit 0; }
echo FETCH_FAILED; exit 4
