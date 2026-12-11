#!/bin/bash
# garden: mk_cal.sh TAG TABLE : WRITE (no submit) a calibration job: one table alone on the g2 walker with --power 1 and the
# INA232 time-series sampler; outputs $D/out/cal/TAG.*
W=/scratch2/dima/power_budget; TAG=$1; TB=$2
cat <<EOB | PUT="stage/tabs stage/bin" GET="out/cal/$TAG.log out/cal/$TAG.psamp.csv $(for i in 0; do echo out/cal/$TAG.$i.csv; done)" $W/scripts/mkjob.sh $TAG
# xpurt-power $TAG: calibration run, table $TB alone (walker g2 of vq-rt-gantt, models stage/tabs/pb.models), board power
# (--power 1: 2 s idle with the models loaded, then the table window) + INA232 time series (psamp, A55 5, SCHED_OTHER nice 10)
set -u
cd \$D; mkdir -p out/cal; export ADSP_LIBRARY_PATH="\$G/htp;\$ADSP_LIBRARY_PATH"
export GMPC_P="17=0.10,18=0.27,63=1,64=40,65=0.02,66=1.0,31=-0.7,32=0.7,33=-0.3,34=2.4,35=-2.75,36=-0.95"
echo THERM0 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
rm -f out/cal/$TAG.stop
taskset -c 5 nice -n 10 python3 \$D/stage/bin/psamp.py out/cal/$TAG.psamp.csv 400 20 out/cal/$TAG.stop > out/cal/$TAG.psamp.log 2>&1 & PS=\$!
timeout 300 \$G/bin/xw_interp_vqa9_g2 mm --platform vq --backend neon --models stage/tabs/pb.models --tables stage/tabs/cal/$TB.table --out out/cal/$TAG --proxy-cpu 16:7,18:6 --fifo 20 --power 1 > out/cal/$TAG.log 2>&1; echo $TAG rc=\$?
touch out/cal/$TAG.stop; wait \$PS; cat out/cal/$TAG.psamp.log
echo THERM1 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
grep -E '^RESULT|POWER|HTPBUSY|GMPCSTAT|EMAPSTAT|VADSTAT|WATCHDOG|rror|fail|SHED' out/cal/$TAG.log | cut -c1-260 | head -24
EOB
