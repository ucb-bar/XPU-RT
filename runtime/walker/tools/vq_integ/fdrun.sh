#!/bin/bash
# host: fdrun.sh ARM REP : one forest_dog re-solve run (tabs/fd/ARM.table, 200 frames + 2 warm) as one arbiter job
A=$1; R=$2; W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_integ; T=fd_${A}_r$R
cat > $W/batch/$T.in <<X
set -u
export ADSP_LIBRARY_PATH="\$D/skel_def;\$ADSP_LIBRARY_PATH"
cd \$D; mkdir -p out/fd; rm -f out/fd/$T.*
echo THERM0 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
timeout 300 bin/xw_interp_vqa9 mm --platform vq --backend neon --neon-h16 1 --models tabs/fd.models --tables tabs/fd/$A.table --out out/fd/$T --proxy-cpu 16:7,18:6 --fifo 20 --power 1 --dump out/fd/$T > out/fd/$T.log 2>&1; echo $T rc=\$?
grep -E '^RESULT|POWER|HTPBUSY|WATCHDOG|rror|refus' out/fd/$T.log | head; md5sum out/fd/$T.*.out
X
cd $W && GET="out/fd/$T.0.csv out/fd/$T.log" VQ_TIMEOUT=420 VQ_PRIO=${VQ_PRIO:-2} scripts/brun.sh $T < batch/$T.in
