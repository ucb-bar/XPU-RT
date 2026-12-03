#!/bin/bash
# garden: [RT=rt] [XF="--defer 1"] mkrun.sh ARM TAG : WRITE (no submit) the board job of one arm (pro | rea | noc) of the high-rate mode run, from
# W/tabs/$RT/scenario.json; branch walker xw_interp_vqa9_hs (b05); capped arms keep the vq default shedding, noc passes --shed 0.
# Submit later with sub.sh TAG (a separate command).
W=/scratch2/dima/vq_rt_gantt/hs; ARM=$1; TAG=$2; RT=${RT:-rt}
read SEQ EP LAT PW SH < <(python3 -c "import json; s=json.load(open('$W/tabs/$RT/scenario.json'))['$ARM']; print(s['seq'], s['epochs'], s['latch_us'], s['prewarm_us'], s['shed'])")
TB=$(python3 -c "import json; print(','.join('tabs/$RT/%s.table' % t for t in json.load(open('$W/tabs/$RT/scenario.json'))['tables']))")
XS="${XF:-}"; [ "$SH" = 0 ] && XS="--shed 0"
cd $W && PUT="$W/tabs" GET="out/$TAG" $(dirname $0)/mkjob.sh $TAG <<EOB
# vq-rt-gantt-hs $TAG: arm $ARM of the high-rate combined workload, real time ($EP mode epochs, 17.0 s), tables $TB,
# mode seq $SEQ, latch $LAT us, prewarm $PW us, shed $SH; branch walker xw_interp_vqa9_hs3 (b09, md5 0e9bb2f6; deferral + events by default on vq), flags: $XS, FIFO 20,
# proxies NPU -> CPU 7, GPU -> CPU 6, board power
set -u
cd \$DH; O=out/$TAG; mkdir -p \$O; rm -f \$O/*; export ADSP_LIBRARY_PATH="\$D/htp;\$ADSP_LIBRARY_PATH"
export GMPC_P="17=0.10,18=0.27,63=1,64=40,65=0.02,66=1.0,31=-0.7,32=0.7,33=-0.3,34=2.4,35=-2.75,36=-0.95"
md5sum bin/xw_interp_vqa9_hs3
echo THERM0 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
timeout 240 bin/xw_interp_vqa9_hs3 mm --platform vq --backend neon --models tabs/hs.models --tables $TB --mode-epochs $EP --mode-warm 0 --mode0 0 --mode-seq $SEQ --mode-latch-us $LAT --mode-prewarm-us $PW --out \$O/$ARM --proxy-cpu 16:7,18:6 --fifo 20 --power 1 $XS > \$O/$ARM.log 2>&1; echo "$ARM rc=\$?"
echo THERM1 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
grep -E '^RESULT|^SHED .*shed_jobs=[1-9]|^DEFER .*=[1-9]|POWER|HTPBUSY|MODEPREWARM|GMPCSTAT|WATCHDOG|rror|fail' \$O/$ARM.log | cut -c1-220 | head -40; wc -l \$O/$ARM.*.csv | tail -1
rm -f \$O/*.out
EOB
