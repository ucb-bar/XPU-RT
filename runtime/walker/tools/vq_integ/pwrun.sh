#!/bin/bash
# host: pwrun.sh NAME TABLE [WALKER FLAGS] : one warm-primitive run (tabs/pw/TABLE.table) with board power, one arbiter job
N=$1; TB=$2; shift 2; FL="$*"; W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_integ; T=pw_$N
cat > $W/batch/$T.in <<B
set -u
export ADSP_LIBRARY_PATH="\$D/skel_def;\$ADSP_LIBRARY_PATH"
cd \$D; mkdir -p out/pw; rm -f out/pw/$T.*
timeout 200 bin/xw_interp_vqa9_m mm --platform vq --backend neon --models tabs/pw.models --tables tabs/pw/$TB.table --out out/pw/$T --proxy-cpu 16:7,18:6 --fifo 20 --power 1 $FL > out/pw/$T.log 2>&1; echo $T rc=\$?
grep -E '^RESULT|POWER|GWARM|HTPBUSY|GMPCSTAT|rror' out/pw/$T.log | head
B
cd $W && GET="out/pw/$T.0.csv out/pw/$T.log" VQ_TIMEOUT=300 VQ_PRIO=${VQ_PRIO:-2} scripts/brun.sh $T < batch/$T.in
