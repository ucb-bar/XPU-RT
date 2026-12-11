#!/bin/bash
# loco-compound, garden: mk_run.sh TAG ARM : WRITE (no submit) one scenario run of arm ARM (tabs/ARM: E / V / X / C [or C_asr +
# C_parse] tables, mode sequence + epochs from results/params.json), cap-shed walker (shedding on), switching settings of the
# arm (pro: latch 6 ms, prewarm 3 ms; rea: latch 2 ms, no prewarm, as vq-rt-gantt), --power 1 + INA232 time series (psamp).
W=/scratch2/dima/loco_compound/board; TAG=$1; ARM=$2
V=${LC_VARIANT:-}; RD=run$V         # LC_VARIANT=_r2: params_r2.json, tabs_r2/, stage/tabs/run_r2/
XA=${XARGS:-}                       # XARGS: extra walker flags (e.g. --shed 0)
MF=${MODELS:-loco.models}           # MODELS: models file in stage/tabs
read SEQ NE LAT PRE TB <<<$(python3 - $ARM "$V" <<'PY'
import json, sys, os
arm, v = sys.argv[1], sys.argv[2]; p = json.load(open(f"/scratch2/dima/loco_compound/board/results/params{v}.json"))["arms"][arm]
tabs = open(f"/scratch2/dima/loco_compound/board/tabs{v}/{arm}/list.txt").read().split()
tb = ",".join(f"stage/tabs/run{v}/{arm}/{os.path.basename(t)}" for t in tabs)
pro = arm.endswith("_pro")
print(p["seq"], sum(int(x.split(":")[1]) for x in p["seq"].split(",")), 6000 if pro else 2000, 3000 if pro else 0, tb)
PY
)
NT=$(echo $TB | tr ',' '\n' | wc -l)
mkdir -p $W/stage/tabs/$RD/$ARM; cp $W/tabs$V/$ARM/*.table $W/tabs$V/$ARM/list.txt $W/stage/tabs/$RD/$ARM/; chmod -R a+rX $W/stage
GETS="out/run/$TAG.log out/run/$TAG.psamp.csv out/run/$TAG.psamp.log $(for i in $(seq 0 $((NT-1))); do echo out/run/$TAG.$i.csv; done | tr "\n" " ")"
cat <<EOB | PUT="stage/tabs/$RD/$ARM stage/tabs/$MF stage/bin" GET="$GETS" $W/scripts/mkjob.sh $TAG
# loco-compound $TAG: scenario run of arm $ARM (seq $SEQ, $NE epochs, latch $LAT us, prewarm $PRE us), cap-shed walker
# (Q566 shedding on unless XARGS='$XA' says otherwise), board power (--power 1) + INA232 time series (psamp on A55 5, nice 10)
set -u
cd \$D; mkdir -p out/run; export ADSP_LIBRARY_PATH="\$G/htp;\$ADSP_LIBRARY_PATH"
export GMPC_P="17=0.10,18=0.27,63=1,64=40,65=0.02,66=1.0,31=-0.7,32=0.7,33=-0.3,34=2.4,35=-2.75,36=-0.95"
echo THERM0 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
taskset -c 5 nice -n 10 python3 \$D/stage/bin/psamp.py out/run/$TAG.psamp.csv 120 20 out/run/$TAG.stop > out/run/$TAG.psamp.log 2>&1 & PS=\$!
timeout 300 \$CS/bin/xw_interp_vqa9_cs mm --platform vq --backend neon --models stage/tabs/$MF --tables $TB --mode-epochs $NE --mode-warm 0 --mode0 0 --mode-seq $SEQ --mode-latch-us $LAT --mode-prewarm-us $PRE --out out/run/$TAG --proxy-cpu 16:7,18:6 --fifo 20 --power 1 $XA > out/run/$TAG.log 2>&1; echo $TAG rc=\$?
touch out/run/$TAG.stop; wait \$PS; cat out/run/$TAG.psamp.log
echo THERM1 \$(for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); case \$t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo \$t=\$(cat \$z/temp);; esac; done)
grep -E '^RESULT|POWER|HTPBUSY|GMPCSTAT|MODEPREWARM|WATCHDOG|rror|fail|^SHED' out/run/$TAG.log | cut -c1-240 | head -40
EOB
