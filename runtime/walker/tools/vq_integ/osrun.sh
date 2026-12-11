#!/bin/bash
# host: fdrun.sh ARM REP : one forest_dog re-solve run (tabs/fd/ARM.table, 200 frames + 2 warm) as one arbiter job
A=$1; R=$2; W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_integ; T=ev_${A}_r$R
cat > $W/batch/$T.in <<X
set -u
export ADSP_LIBRARY_PATH="\$D/skel_def;\$ADSP_LIBRARY_PATH"
cd \$D; mkdir -p out/ev; rm -f out/ev/$T.*
echo THERM0 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
timeout 400 /home/arduino/xpurt_vq_offload/bin/xw_interp_vqa9_c mm --platform vq --backend neon --neon-h16 1 --models tabs/ev_off.models --tables tabs/ev/${A}_single.table --out out/ev/$T --proxy-cpu 16:7,18:6 --fifo 20 --power 1 --dump out/ev/$T > out/ev/$T.log 2>&1; echo $T rc=\$?
grep -E '^RESULT|POWER|HTPBUSY|WATCHDOG|rror|refus' out/ev/$T.log | head; md5sum out/ev/$T.*.out
X
cd $W && GET="out/ev/$T.0.csv out/ev/$T.log" VQ_TIMEOUT=520 VQ_PRIO=${VQ_PRIO:-2} scripts/brun.sh $T < batch/$T.in
