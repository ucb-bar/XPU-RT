#!/bin/bash
F=/home/arduino/vq/vsros/a9/fd; V=$1; L=$2; O=$3; IT=${4:-1}; WM=${5:-0}
vqrun --ctx $F/ctx/fastdepth_$V.bin --inputs $F/$L --outdir $F/$O --iters $IT --warm $WM --perf burst 2>&1 | grep -E "RESULT|ERR" | sed "s/^/VENDOR $O /"
