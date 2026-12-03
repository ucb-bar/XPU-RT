#!/bin/bash
# garden: mk_run.sh TAG TABDIR SEQ NE [TIMEOUT_S] : WRITE (no submit) one walker run of the tables listed in
# $W/stage/tabs/TABDIR/list.txt (comma list, table index = position) with mode sequence SEQ (NE epochs in total), the
# case-tables walker (whisper-npu wn3, Q576 defaults on --platform vq), models stage/tabs/pp.models, proactive switching
# (latch 6 ms, prewarm 3 ms), --power 1 + INA232 time series (psamp on A55 5, nice 10, 20 ms).
# env: PRE (extra board commands before the run, e.g. sensor listing), ENVX (exported before the walker, e.g.
# XK_HTP_POWER=0), WRAP (command prefix of the walker, e.g. "uclampset -M 512").
W=/scratch2/dima/power_pareto; TAG=$1; TD=$2; SEQ=$3; NE=$4; TO=${5:-300}
L=$(cat $W/stage/tabs/$TD/list.txt); TB=$(echo $L | tr ',' '\n' | sed "s#^#stage/tabs/$TD/#" | paste -sd,)
NT=$(echo $L | tr ',' '\n' | wc -l)
chmod -R a+rX $W/stage
cat <<EOB | PUT="stage/tabs/pp.models stage/tabs/$TD stage/bin" GET="out/run/$TAG.log out/run/$TAG.psamp.csv $(for i in $(seq 0 $((NT-1))); do echo -n "out/run/$TAG.$i.csv "; done)" $W/scripts/mkjob.sh $TAG
# power-pareto $TAG: tables $TD ($L), seq $SEQ ($NE epochs); walker wn3 (case-tables), --power 1 + psamp
set -u
cd \$D; mkdir -p out/run; rm -f out/run/$TAG.*; export ADSP_LIBRARY_PATH="\$G/htp;\$ADSP_LIBRARY_PATH"
export GMPC_P="17=0.10,18=0.27,63=1,64=40,65=0.02,66=1.0,31=-0.7,32=0.7,33=-0.3,34=2.4,35=-2.75,36=-0.95"
${PRE:-true}
${ENVX:+export $ENVX}
md5sum \$WN/bin/xw_interp_vqa9_wn3
echo THERM0 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
taskset -c 5 nice -n 10 python3 \$D/stage/bin/psamp.py out/run/$TAG.psamp.csv $((TO-20)) 20 out/run/$TAG.stop > out/run/$TAG.psamp.log 2>&1 & PS=\$!
timeout $TO ${WRAP:-} \$WN/bin/xw_interp_vqa9_wn3 mm --platform vq --backend neon --models stage/tabs/pp.models --tables $TB --mode-epochs $NE --mode-warm 0 --mode0 0 --mode-seq $SEQ --mode-latch-us 6000 --mode-prewarm-us 3000 --out out/run/$TAG --proxy-cpu 16:7,18:6 --fifo 20 --power 1 > out/run/$TAG.log 2>&1; echo $TAG rc=\$?
touch out/run/$TAG.stop; wait \$PS; cat out/run/$TAG.psamp.log
echo THERM1 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
grep -E '^RESULT|^SHED .*shed_jobs=[1-9]|^DEFER .*=[1-9]|^EVENT|POWER|HTPBUSY|HTPINIT|GMPCSTAT|EMAPSTAT|VADSTAT|MODEPREWARM|WATCHDOG|rror|fail' out/run/$TAG.log | cut -c1-240 | head -60
rm -f out/run/$TAG.*.out
echo END \$(date -Is)
EOB
