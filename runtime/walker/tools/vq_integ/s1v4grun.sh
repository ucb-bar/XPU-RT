#!/bin/bash
# host: s1run.sh ARM REP : scenario-1 mode run (M0-M3 tables, scripted sequence) as one arbiter job
# ARM: np = no prewarm; pw = prewarm at the switch latch (GPU warm kernel 3 ms, NPU early wakeup 3 ms, latched 6 ms ahead)
A=$1; R=$2; W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_integ; T=s1v4g_${A}_r$R
SEQ="0:5,1:5,2:10,3:5,2:5,1:5,0:5,0:5,1:5,2:10,3:5,2:5,1:5,0:5,0:5,1:5,2:10,3:5,2:5,1:5,0:5"
X="--mode-latch-us 2000"; [ $A = pw ] && X="--mode-latch-us 6000 --mode-prewarm-us 3000"
cat > $W/batch/$T.in <<B
set -u
export ADSP_LIBRARY_PATH="\$D/skel_def;\$ADSP_LIBRARY_PATH"
cd \$D; mkdir -p out/s1; rm -f out/s1/$T.*
GMPC_P="17=0.10,18=0.27,63=1,64=40,65=0.02,66=1.0,31=-0.7,32=0.7,33=-0.3,34=2.4,35=-2.75,36=-0.95" timeout 300 bin/xw_interp_vqa9_c mm --platform vq --backend neon --models tabs/s1v4.models --tables tabs/s1v4g/M0.table,tabs/s1v4g/M1.table,tabs/s1v4g/M2.table,tabs/s1v4g/M3.table --mode-epochs 120 --mode-warm 0 --mode0 0 --mode-seq $SEQ $X --out out/s1/$T --proxy-cpu 16:7,18:6 --fifo 20 --power 1 > out/s1/$T.log 2>&1; echo $T rc=\$?
grep -E '^RESULT|POWER|MODEPREWARM|GMPCSTAT|WATCHDOG|rror' out/s1/$T.log | head -20
B
cd $W && GET="out/s1/$T.0.csv out/s1/$T.1.csv out/s1/$T.2.csv out/s1/$T.3.csv out/s1/$T.log" VQ_TIMEOUT=420 VQ_PRIO=${VQ_PRIO:-2} scripts/brun.sh $T < batch/$T.in
