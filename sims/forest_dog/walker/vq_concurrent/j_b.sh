#!/bin/bash
# ARBITER JOB (qcom, vq-concurrent, measurement B): one run. usage: j_b.sh NAME MODE [CFG] [ARG]
#   npu                 R0 perception on the NPU alone (tabs/b/npu.table)
#   npus                R0 perception + student on the NPU alone (tabs/b/npus.table)
#   mpc CFG [LEAD]      GPU MPC alone (walker gmpc kind, hart 18 on CPU 6); LEAD > 0: GMPC_PREWARM_MS
#   student             fp16 NEON student alone at 50 Hz on the 4 A78C (vq-neon16 walker)
#   npu_mpc CFG         perception (NPU) + MPC (GPU) in one walker
#   conc CFG            npu_mpc + the CPU student process
#   mpcneon CFG [PX]    MPC on 4 A78C NEON (gmpc_bench, periodic) alone (PX empty) or beside the walker npus.table with
#                       NPU proxy PX (16:3 = an A78C used by the MPC, 16:7 = an A55)
# A 5 Hz sampler logs CPU / GPU / DDR clocks and temperatures to out/NAME.clk.
set -uo pipefail
S="$ARBITER_SSH"; W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_concurrent; D=/home/arduino/xpurt_vq_conc; N=$1; M=$2; C=${3:-}; X=${4:-}
O=$W/out/runs; mkdir -p $O
( cd $W && tar czf - tabs ) | $S "cd $D && rm -rf tabs && tar xzf -"
$S "bash -s" <<BOARD
source /home/arduino/vq/env.sh >/dev/null 2>&1
export OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd ADSP_LIBRARY_PATH="$D/skel_def;\$ADSP_LIBRARY_PATH"
cd $D; mkdir -p out; rm -f out/$N.*
DV=\$(ls -d /sys/class/devfreq/* 2>/dev/null | tr '\n' ' ')
( echo "# t cpu0 cpu2 cpu4 gpuclk \$(for d in \$DV; do basename \$d; done | tr '\n' ' ') temps(nsp gpu cpu0 cpu1 ddr)"
  while :; do echo "\$(date +%s.%N) \$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq /sys/devices/system/cpu/cpu2/cpufreq/scaling_cur_freq /sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq /sys/class/kgsl/kgsl-3d0/gpuclk | tr '\n' ' ') \$(for d in \$DV; do cat \$d/cur_freq 2>/dev/null || echo -; done | tr '\n' ' ') \$(for z in /sys/class/thermal/thermal_zone*; do case \$(cat \$z/type) in nsp-0-0-0*|gpuss-0*|cpu-0-0-0*|cpu-1-0-0*|ddrss-0*) cat \$z/temp;; esac; done | tr '\n' ' ')"; sleep 0.2; done ) > out/$N.clk 2>/dev/null &
SP=\$!
echo "CLOCK_MONOTONIC_AT_START \$(awk '{print \$1}' /proc/uptime) \$(date +%s.%N)"
WK=bin/xw_interp_vqa9_gm
STU() { ( cd /home/arduino/xpurt_vq_neon16/up && timeout 120 /home/arduino/xpurt_vq_neon16/bin/xw_interp_arm mm --platform vq --backend neon --neon-h16 1 --models wk/neon16.models --tables $D/tabs/b/student_cpu.table --out $D/out/$N.stu --fifo 20 > $D/out/$N.stu.log 2>&1 ); }
case $M in
  npu) timeout 300 \$WK mm --platform vq --backend neon --models tabs/R0ns.models --tables tabs/b/npu.table --out out/$N --proxy-cpu 16:7 --fifo 20 --power 1 > out/$N.log 2>&1 ;;
  npus) timeout 300 \$WK mm --platform vq --backend neon --models tabs/R0.models --tables tabs/b/npus.table --out out/$N --proxy-cpu 16:7 --fifo 20 --power 1 > out/$N.log 2>&1 ;;
  mpc) [ -n "$X" ] && export GMPC_PREWARM_MS=$X; timeout 300 \$WK mm --platform vq --backend neon --models tabs/b/${C}_only.models --tables tabs/b/mpc_$C.table --out out/$N --proxy-cpu 18:6 --fifo 20 --power 1 > out/$N.log 2>&1 ;;
  student) STU ;;
  npu_mpc) timeout 300 \$WK mm --platform vq --backend neon --models tabs/b/$C.models --tables tabs/b/npu_mpc_$C.table --out out/$N --proxy-cpu 16:7,18:6 --fifo 20 --power 1 > out/$N.log 2>&1 ;;
  conc) STU & SPID=\$!; sleep 2
        timeout 300 \$WK mm --platform vq --backend neon --models tabs/b/$C.models --tables tabs/b/npu_mpc_$C.table --out out/$N --proxy-cpu 16:7,18:6 --fifo 20 --power 1 > out/$N.log 2>&1
        wait \$SPID ;;
  mpcneon) case "$C" in light) A="--N 512 --H 16 --nd 2 --hn 4 --period 20 --iters 1000";; middle) A="--N 1024 --H 16 --nd 2 --hn 4 --period 20 --iters 1000";; heavy) A="--N 2048 --H 25 --nd 4 --hn 5 --period 100 --iters 200";; esac
        if [ -n "$X" ]; then timeout 300 \$WK mm --platform vq --backend neon --models tabs/R0.models --tables tabs/b/npus_long.table --out out/$N --proxy-cpu $X --fifo 20 --power 1 > out/$N.log 2>&1 & WP=\$!; sleep 15; fi
        GMPC_CPU_PIN=0,1,2,3 timeout 200 bin/gmpc_bench --model full --backend cpu --threads 4 --nsub 2 --warm 3 \$A --trace out/$N.gmpc --pin 0 > out/$N.gmpc.log 2>&1
        grep GMPC out/$N.gmpc.log; [ -n "$X" ] && wait \$WP ;;
esac
echo $N rc=\$?
kill \$SP
grep -E '^RESULT|HTPINIT|GMPCMODEL|GMPCSTAT|POWER|HTPBUSY|WATCHDOG|rror|htp:' out/$N.log out/$N.stu.log 2>/dev/null | head -30
head -2 out/$N.clk; tail -1 out/$N.clk; uptime
BOARD
$S "cd $D/out && tar czf - $N.*" | tar xzf - -C $O; echo FETCHED
