#!/bin/bash
# host: mkrun.sh TAG TABLE MODELS [EPOCHS-unused] : WRITE one walker-run job (no submit) with the xpurt-cap-shed walker
# ($D/bin/xw_interp_vqa9_cs) and its DEFAULTS (no --shed flag: shedding on for --platform vq); TABLE / MODELS are paths
# relative to $D (tabs/..., tabs_nocap/...) or absolute board paths. XA = extra walker flags. Submit with sub.sh TAG.
W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/xpurt_cap_shed_board; N=$1; T=$2; M=$3
cd $W && PUT="$W/tabs $W/tabs_nocap" GET="out/runs/$N.0.csv out/runs/$N.log" bash ${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/xpurt_cap_shed/runtime/walker/tools/vq_cap_shed/mkjob.sh $N <<EOB
# xpurt-cap-shed walker run $N: walker xw_interp_vqa9_cs (g1 sources + Q566 shedding), skel of the hard-smoke copy (a66c3aaf), table $T, models $M
set -u
export ADSP_LIBRARY_PATH="\$HS/skel;\$ADSP_LIBRARY_PATH"; mkdir -p \$D/out/runs
echo THERM0 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
timeout 300 bin/xw_interp_vqa9_cs mm --platform vq --backend neon --models $M --tables $T --out out/runs/$N --proxy-cpu 16:7 --fifo 20 --power 1 ${XA:-} > out/runs/$N.log 2>&1; echo "$N rc=\$?"
echo THERM1 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
grep -E '^RESULT|^SHED|^MMSHED|POWER|HTPBUSY|WATCHDOG|rror|refus|unsafe' out/runs/$N.log | cut -c1-240 | head -30
EOB
