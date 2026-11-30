#!/bin/bash
# A7 K1 arbiter job: vendor build on 16 COCO images on the K1 (a7bench_c), output cast to float16 on the board, gzipped and
# fetched with retries -> arb/out/agree/<model>.<variant>.<rt>.f16.   k1agree.sh <model> <variant> <rt> <S>
set -uo pipefail
A=/scratch2/dima/vsros_sweep/a7_riscv; R=/root/dima_vsros_a7_k1; S="$ARBITER_SSH"; m=$1; v=$2; rt=$3; SZ=$4; n=$m.$v.$rt
mkdir -p $A/arb/out/agree
$S "mkdir -p $R/a17in $R/res && cat > $R/a17in/coco16_$SZ.bin" < $A/a17/k1in16/coco16_$SZ.bin
source $A/arb/jobs/k1fetch.sh
$S "cd $R/onnx && timeout 300 ../board/a7bench_c $m.$v.onnx $rt k1 ../a17in/coco16_$SZ.bin 16 $m.calib.bin ../res/$n.ag | tail -1 && cd ../res && python3 -c \"import numpy as np; np.fromfile('$n.ag', np.float32).astype(np.float16).tofile('$n.f16')\""
k1fetch $R/res/$n.f16 $A/arb/out/agree/$n.f16 && { echo "JOBRC $n rc=0"; exit 0; }
echo "FETCH_FAILED $n"; exit 4
