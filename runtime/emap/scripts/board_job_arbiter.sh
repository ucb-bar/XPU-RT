#!/bin/bash
# ARBITER JOB (qcom, vq-newcomp): runtime/emap on the VENTUNO (A78C NEON + OpenMP, Adreno 623 OpenCL).
# usage: emap.sh data|val|b2b|rel
#  data: upload the recorded frames (once)
#  val:  build; dumps of every config for gpu (write / mapped input) and cpu 4T -> host emap_out/board/
#  b2b IMG: back-to-back latency sweep (5 passes of 105 frames), every map config x {gpu, cpu 1T A78C, cpu 4T A78C, cpu 1T A55}
# cores: 0-3 Cortex-A78C (CPU part 0xd4b), 4-7 Cortex-A55 (0xd05)
#  rel2: released at 10 Hz, diagnosis: GPU device times while released (EMAP_PROF), GPU prewarm 2 / 5 ms,
#        CPU 2 threads, CPU 4 threads with spinning workers (OMP_WAIT_POLICY=active)
#  rel:  released at 10 Hz (period 100 ms) for 3 configs x {gpu, gpu perf high, cpu 4T, cpu 1T}
XR=${XPURT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}   # XPU-RT checkout (default: this one)
set -uo pipefail
S="$ARBITER_SSH"; W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_newcomp; D=/home/arduino/xpurt_vq_newcomp/emap; MODE=$1; IMG=${2:-}
if [ $MODE = data ]; then
  tar -C $W -chf - emap_data/frames_106x60.bin emap_data/frames_212x120.bin emap_data/frames_424x240.bin | $S "mkdir -p $D && tar -C $D -xf - && md5sum $D/emap_data/*.bin"; exit $?
fi
rm -rf $W/stage/emap && mkdir -p $W/stage/emap && cp -r $XR/runtime/emap/src $XR/runtime/emap/tools $XR/runtime/emap/Makefile $W/stage/emap/
tar -C $W/stage -chf - emap | $S "mkdir -p $D && rm -rf $D/emap && tar -C $D -xf -" || exit 1
$S "bash -s" <<X
set -u
cd $D/emap; export OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd; export PATH=\$PATH:/usr/bin:/bin
echo START \$(date -Is) load=\$(cut -d' ' -f1-3 /proc/loadavg)
make -s build/emap_bench 2>&1 | grep -v warning | head; [ -x build/emap_bench ] || { echo BUILD_FAIL; exit 1; }
B=$D/emap/build/emap_bench; F=$D/emap_data; mkdir -p $D/out; cd $D/out
CFGS="61:0.04 101:0.04 64:0.02 128:0.02"; IMGS="106x60 212x120 424x240"
case $MODE in
val) rm -f v_*.bin
  for im in \$IMGS; do for cf in \$CFGS; do n=\${cf%:*}; r=\${cf#*:}
    \$B \$F/frames_\$im.bin --n \$n --res \$r --backend gpu --iters 1 --dump v_gpu_\${im}_\${n}_\$r.bin | grep RESULT
    \$B \$F/frames_\$im.bin --n \$n --res \$r --backend gpu --map 1 --iters 1 --dump v_gpum_\${im}_\${n}_\$r.bin | grep RESULT
    GOMP_CPU_AFFINITY="0 1 2 3" OMP_WAIT_POLICY=active \$B \$F/frames_\$im.bin --n \$n --res \$r --threads 4 --iters 1 --dump v_cpu4_\${im}_\${n}_\$r.bin | grep RESULT
  done; done ;;
b2b)
  for im in $IMG; do for cf in \$CFGS; do n=\${cf%:*}; r=\${cf#*:}
    \$B \$F/frames_\$im.bin --n \$n --res \$r --backend gpu --iters 5 | grep RESULT
    EMAP_PROF=1 \$B \$F/frames_\$im.bin --n \$n --res \$r --backend gpu --iters 2 | grep RESULT | sed 's/RESULT/PROF/'
    GOMP_CPU_AFFINITY="3" \$B \$F/frames_\$im.bin --n \$n --res \$r --threads 1 --iters 5 | grep RESULT | sed 's/RESULT/RESULT_A78x1/'
    GOMP_CPU_AFFINITY="0 1 2 3" OMP_WAIT_POLICY=active \$B \$F/frames_\$im.bin --n \$n --res \$r --threads 4 --iters 5 | grep RESULT | sed 's/RESULT/RESULT_A78x4/'
    GOMP_CPU_AFFINITY="7" \$B \$F/frames_\$im.bin --n \$n --res \$r --threads 1 --iters 5 | grep RESULT | sed 's/RESULT/RESULT_A55x1/'
  done; done ;;
rel)
  for c in 106x60:61:0.04 212x120:101:0.04 424x240:128:0.02; do im=\${c%%:*}; x=\${c#*:}; n=\${x%:*}; r=\${x#*:}
    \$B \$F/frames_\$im.bin --n \$n --res \$r --backend gpu --iters 1 --period-ms 100 | grep RESULT
    EMAP_PERF=high \$B \$F/frames_\$im.bin --n \$n --res \$r --backend gpu --iters 1 --period-ms 100 | grep RESULT | sed 's/RESULT/RESULT_PERFHIGH/'
    GOMP_CPU_AFFINITY="0 1 2 3" \$B \$F/frames_\$im.bin --n \$n --res \$r --threads 4 --iters 1 --period-ms 100 | grep RESULT | sed 's/RESULT/RESULT_A78x4/'
    GOMP_CPU_AFFINITY="3" \$B \$F/frames_\$im.bin --n \$n --res \$r --threads 1 --iters 1 --period-ms 100 | grep RESULT | sed 's/RESULT/RESULT_A78x1/'
  done ;;
rel2)
  for c in 106x60:61:0.04 424x240:128:0.02; do im=\${c%%:*}; x=\${c#*:}; n=\${x%:*}; r=\${x#*:}
    EMAP_PROF=1 \$B \$F/frames_\$im.bin --n \$n --res \$r --backend gpu --iters 1 --period-ms 100 | grep RESULT | sed 's/RESULT/RESULT_GPUPROF/'
    for pw in 2 5; do \$B \$F/frames_\$im.bin --n \$n --res \$r --backend gpu --iters 1 --period-ms 100 --prewarm-ms \$pw | grep RESULT | sed "s/RESULT/RESULT_PREWARM\$pw/"; done
    GOMP_CPU_AFFINITY="2 3" \$B \$F/frames_\$im.bin --n \$n --res \$r --threads 2 --iters 1 --period-ms 100 | grep RESULT | sed 's/RESULT/RESULT_A78x2/'
    GOMP_CPU_AFFINITY="0 1 2 3" OMP_WAIT_POLICY=active \$B \$F/frames_\$im.bin --n \$n --res \$r --threads 4 --iters 1 --period-ms 100 | grep RESULT | sed 's/RESULT/RESULT_A78x4spin/'
    GOMP_CPU_AFFINITY="7" \$B \$F/frames_\$im.bin --n \$n --res \$r --threads 1 --iters 1 --period-ms 100 | grep RESULT | sed 's/RESULT/RESULT_A55x1/'
  done ;;
esac
echo END \$(date -Is)
X
rc=$?
if [ $MODE = val ]; then umask 000; mkdir -p $W/emap_out/board; $S "cd $D/out && tar -cf - v_*.bin" | tar -C $W/emap_out/board -xf -; fi
exit $rc
