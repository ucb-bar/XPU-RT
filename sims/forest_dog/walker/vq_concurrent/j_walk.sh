#!/bin/bash
# ARBITER JOB (qcom, vq-concurrent): upload tabs/, one walker run on the board, fetch the outputs.
# usage: j_walk.sh NAME MODELS TABLES PROXY [EXTRA_ENV] [SKEL def|ut] [EXTRA_ARGS]
#   NAME out/<NAME>.* on the board and in $W/out/runs; TABLES comma list relative to the board dir.
set -uo pipefail
S="$ARBITER_SSH"; W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_concurrent; D=/home/arduino/xpurt_vq_conc; N=$1; MO=$2; TB=$3; PX=$4; EV=${5:-}; K=${6:-def}; XA=${7:-}
O=$W/out/runs; mkdir -p $O
( cd $W && tar czf - tabs ) | $S "cd $D && rm -rf tabs && tar xzf -"
$S "source /home/arduino/vq/env.sh; export OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd ADSP_LIBRARY_PATH=\"$D/skel_$K;\$ADSP_LIBRARY_PATH\"; cd $D; mkdir -p out; rm -f out/$N.*
  echo THERM0 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|cpu-1-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
  env $EV timeout 500 bin/xw_interp_vqa9 mm --platform vq --backend neon --models tabs/$MO --tables $TB --out out/$N --proxy-cpu $PX --fifo 20 --power 1 --dump out/$N $XA > out/$N.log 2>&1; echo $N rc=\$?
  echo THERM1 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|cpu-1-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
  grep -E '^RESULT|HTPINIT|HTPMODEL|HTPCUT|HOIST|POWER|HTPBUSY|WATCHDOG|rror|htp:|refus|unsafe' out/$N.log | head -40; md5sum out/$N.*.out; uptime"
$S "cd $D/out && tar czf - $N.*" | tar xzf - -C $O; echo FETCHED
