#!/bin/bash
# build_segs.sh DIR NAME NSEG VARIANT : HTP v75 contexts for every segment (scripts/build_ctx.sh; fp16 needs no calibration)
D=$1; N=$2; S=$3; V=$4
for k in $(seq 0 $((S-1))); do
  GRAPH=${N}_s${k}_fp32 /scratch/dima/ventuno/scripts/build_ctx.sh $D ${N}_s$k $V > $D/build_${N}_s${k}_$V.log 2>&1 && echo "OK $N s$k" || echo "FAIL $N s$k"
done
