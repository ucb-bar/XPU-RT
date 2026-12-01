#!/bin/bash
# A7 K1 arbiter job: isolated latency of every candidate build of ONE network (a7bench_c: median of 20 after 5 warm-ups,
# vendor ORT default threading, no affinity), one A7C line per build.   k1lat.sh <model>
set -uo pipefail
R=/root/dima_vsros_a7_k1; m=$1
$ARBITER_SSH "cd $R/onnx && for v in fp32 fp16 qdq_s8 qdq_u8; do for rt in cpu ep; do echo \"JOB $m \$v \$rt\"; timeout 120 ../board/a7bench_c $m.\$v.onnx \$rt k1 $m.held.bin 0 $m.calib.bin /dev/null 2>&1 | grep -E 'A7C|terminate|what' | tail -2; done; done"
echo "JOBRC lat_$m rc=0"
