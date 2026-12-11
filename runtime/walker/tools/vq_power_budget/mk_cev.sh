#!/bin/bash
# garden: mk_cev.sh TAG : WRITE (no submit) the command-energy calibration run: E = R5 5 Hz frames between single command
# events (ASR only, parser only, parser stretched 400 ms, full command stretch 0 / 400 / 800 ms), 3 repetitions; tables
# tabs/cev/{E,F0,F4,F8,A,P0,P4}.table, mode sequence tabs/cev/seq.txt; walker g2, --power 1 + INA232 time series
W=/scratch2/dima/power_budget; TAG=$1; read SEQ NE < $W/tabs/cev/seq.txt
mkdir -p $W/stage/tabs/run; rm -rf $W/stage/tabs/run/cev; cp -r $W/tabs/cev $W/stage/tabs/run/cev; chmod -R a+rX $W/stage
cat <<EOB | PUT="stage/tabs stage/bin" GET="out/run/$TAG.log out/run/$TAG.psamp.csv $(for i in 0 1 2 3 4 5 6; do echo -n "out/run/$TAG.$i.csv "; done)" $W/scripts/mkjob.sh $TAG
# xpurt-power $TAG: command-energy calibration (Q574 follow-up): single command events between R5 5 Hz frames, 3 x 6 events,
# walker g2 of vq-rt-gantt, latch 6 ms, prewarm 3 ms, board power (--power 1) + INA232 time series (psamp, A55 5)
set -u
cd \$D; mkdir -p out/run; export ADSP_LIBRARY_PATH="\$G/htp;\$ADSP_LIBRARY_PATH"
export GMPC_P="17=0.10,18=0.27,63=1,64=40,65=0.02,66=1.0,31=-0.7,32=0.7,33=-0.3,34=2.4,35=-2.75,36=-0.95"
echo THERM0 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
R=stage/tabs/run/cev; TB=\$R/E.table,\$R/F0.table,\$R/F4.table,\$R/F8.table,\$R/A.table,\$R/P0.table,\$R/P4.table
rm -f out/run/$TAG.stop
taskset -c 5 nice -n 10 python3 \$D/stage/bin/psamp.py out/run/$TAG.psamp.csv 400 20 out/run/$TAG.stop > out/run/$TAG.psamp.log 2>&1 & PS=\$!
timeout 300 \$G/bin/xw_interp_vqa9_g2 mm --platform vq --backend neon --models stage/tabs/pb.models --tables \$TB --mode-epochs $NE --mode-warm 0 --mode0 0 --mode-seq $SEQ --mode-latch-us 6000 --mode-prewarm-us 3000 --out out/run/$TAG --proxy-cpu 16:7,18:6 --fifo 20 --power 1 > out/run/$TAG.log 2>&1; echo $TAG rc=\$?
touch out/run/$TAG.stop; wait \$PS; cat out/run/$TAG.psamp.log
echo THERM1 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
grep -E '^RESULT|POWER|HTPBUSY|MODEPREWARM|WATCHDOG|rror|fail|SHED' out/run/$TAG.log | cut -c1-240 | head -24
EOB
