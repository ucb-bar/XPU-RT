#!/bin/bash
# garden: mk_ep.sh TAG FAMILY : WRITE (no submit) one energy-profiling harness run (code/ep_tables.py output in
# eph/FAMILY): walker wn3 (case-tables / whisper-npu stack), models eph/FAMILY/ep.models, --shed 0 --defer 0 (every job
# runs), no switch prewarm, --power 1 + INA232 series (psamp on A55 5, nice 10, 20 ms). env PRE: extra board commands.
W=/scratch2/dima/power_pareto; TAG=$1; F=$2
read SEQ NE < $W/eph/$F/seq.txt
L=$(cat $W/eph/$F/list.txt); TB=$(echo $L | tr ',' '\n' | sed "s#^#eph/$F/#" | paste -sd,)
NT=$(echo $L | tr ',' '\n' | wc -l)
RS=$(python3 -c "import json; print(int(json.load(open('$W/eph/$F/meta.json'))['est_run_s']))"); TO=$((RS + 120))
chmod -R a+rX $W/eph $W/stage
cat <<EOB | PUT="eph/$F stage/bin" GET="out/ep/$TAG.log out/ep/$TAG.psamp.csv $(for i in $(seq 0 $((NT-1))); do echo -n "out/ep/$TAG.$i.csv "; done)" $W/scripts/mkjob.sh $TAG
# power-pareto $TAG: energy-profiling harness, family $F ($NT tables, $NE epochs, ~$RS s): interleaved OFF / ON blocks
set -u
cd \$D; mkdir -p out/ep; rm -f out/ep/$TAG.*; export ADSP_LIBRARY_PATH="\$G/htp;\$ADSP_LIBRARY_PATH"
export GMPC_P="17=0.10,18=0.27,63=1,64=40,65=0.02,66=1.0,31=-0.7,32=0.7,33=-0.3,34=2.4,35=-2.75,36=-0.95"
${PRE:-true}
md5sum \$WN/bin/xw_interp_vqa9_wn3
echo THERM0 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
taskset -c 5 nice -n 10 python3 \$D/stage/bin/psamp.py out/ep/$TAG.psamp.csv $((TO-10)) 20 out/ep/$TAG.stop > out/ep/$TAG.psamp.log 2>&1 & PS=\$!
timeout $TO \$WN/bin/xw_interp_vqa9_wn3 mm --platform vq --backend neon --models eph/$F/ep.models --tables $TB --mode-epochs $NE --mode-warm 0 --mode0 0 --mode-seq $SEQ --out out/ep/$TAG --proxy-cpu 16:7,18:6 --fifo 20 --shed 0 --defer 0 --power 1 > out/ep/$TAG.log 2>&1; echo $TAG rc=\$?
touch out/ep/$TAG.stop; wait \$PS; cat out/ep/$TAG.psamp.log
echo THERM1 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
grep -E '^RESULT|POWER|HTPBUSY|HTPINIT|GMPCSTAT|EMAPSTAT|VADSTAT|ASRNPU|WATCHDOG|rror|fail' out/ep/$TAG.log | cut -c1-240 | head -40
rm -f out/ep/$TAG.*.out
echo END \$(date -Is)
EOB
