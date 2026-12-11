#!/bin/bash
# ARBITER JOB (qcom, vq-concurrent): latency against the idle gap before a job (wake-up after idle), one process sweep.
# usage: j_wake.sh NAME MODE
#   gpu       gmpc_bench light (N512 H16 Nd2, joint limits) periodic, period 0 (b2b) 10 20 40 60 80 100 150 200 ms
#   gpuwarm   the same at 100 / 200 ms with --prewarm 2 / 5 ms and --keepwarm 20 / 50 ms
#   npu       htp ddpm student (fp16 HMX, hoisting) --period-ms 0 5 10 20 50 100 200; DA-V2 252 --period-ms 0 100 250 500
#             (early wakeup default: HTP_EWAKE_US 1000)
#   npunoew   the same with HTP_EWAKE_US=0 (no early wakeup packet)
set -uo pipefail
S="$ARBITER_SSH"; W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_concurrent; D=/home/arduino/xpurt_vq_conc; N=$1; M=$2
O=$W/out/runs; mkdir -p $O
$S "bash -s" <<BOARD
source /home/arduino/vq/env.sh >/dev/null 2>&1
export OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd ADSP_LIBRARY_PATH="$D/skel_def;\$ADSP_LIBRARY_PATH"
cd $D; mkdir -p out; rm -f out/$N.*
echo "kgsl idle_timer=\$(cat /sys/class/kgsl/kgsl-3d0/idle_timer) gpuclk=\$(cat /sys/class/kgsl/kgsl-3d0/gpuclk) min=\$(cat /sys/class/kgsl/kgsl-3d0/min_clock_mhz) max=\$(cat /sys/class/kgsl/kgsl-3d0/max_clock_mhz)"
G="bin/gmpc_bench --model full --backend gpu --N 512 --H 16 --nd 2 --hn 4 --nsub 2 --warm 3 --pin 6 --trace out/$N.trace"
DL=/home/arduino/vq/aocl/models/dlm
case $M in
  gpu) for P in 0 10 20 40 60 80 100 150 200; do it=40; [ \$P -ge 100 ] && it=25; \$G --period \$P --iters \$it | grep GMPC; done ;;
  gpuwarm) for P in 100 200; do for A in "--prewarm 2" "--prewarm 5" "--keepwarm 20" "--keepwarm 50"; do \$G --period \$P --iters 25 \$A | grep GMPC; done; done ;;
  npu|npunoew)
    [ $M = npunoew ] && export HTP_EWAKE_US=0
    for P in 0 5 10 20 50 100 200; do it=8; [ \$P -ge 100 ] && it=4
      echo "== ddpm period \$P"; HTP_F16HMX=1 HTP_SDPA_HMX=1 HTP_BMM_HMX=1 HTP_HOIST=1 timeout 120 bin/htp ddpm \$DL/f16/pk.plan \$DL/f16/pk.wblob \$DL/f16/pk.cblob --win \$DL/win_5.bin --sched \$DL/sched_5.bin --temb \$DL/temb.bin --iters \$it --nwin 8 --period-ms \$P 2>&1 | grep -E 'RESULT|htp:'; done
    for P in 0 100 250 500; do it=20; [ \$P -ge 250 ] && it=12
      echo "== da2 period \$P"; HTP_F16HMX=1 HTP_SDPA_HMX=1 HTP_BMM_HMX=1 timeout 120 bin/htp run /home/arduino/xpurt_vq_kern/da2/pk.plan /home/arduino/xpurt_vq_kern/da2/pk.wblob /home/arduino/xpurt_vq_kern/da2/pk.cblob --in /home/arduino/xpurt_vq_kern/da2/in1.bin --iters \$it --warm 2 --period-ms \$P 2>&1 | grep -E 'RESULT|htp:'; done ;;
esac
uptime
BOARD
$S "cd $D/out && tar czf - $N.* 2>/dev/null" | tar xzf - -C $O 2>/dev/null; echo FETCHED
