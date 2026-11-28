#!/bin/bash
# cpsat_ab.sh GEN SR OUTDIR: --solver cpsat on work/specs/g_SR.json with the fixed (k3-mm-kernopt) and the unfixed
# (e1b248f) XPU-RT, same gen tree, 1 CP-SAT worker, time limit ${TL:-120} s
cd /scratch2/dima/k3_mmkopt
G=$(readlink -f $1); SR=$2; O=$(readlink -m $3); mkdir -p $O
for v in fix:XPU-RT nofix:XPU-RT_nofix; do IFS=: read tag X <<< $v
  X=/scratch2/dima/k3_mmkopt/$X; NAME=g_${SR}__cp${tag}$$
  TMP=$(mktemp -d /scratch2/dima/k3_mmkopt/work/.cp.XXXX); cp work/specs/g_$SR.json $TMP/$NAME.json
  python3 - $TMP/$NAME.json ${TL:-120} <<'PY'
import json, sys
p = sys.argv[1]; s = json.load(open(p)); s["scheduler"]["cpsat_time_limit"] = float(sys.argv[2]); s["scheduler"]["time_limit"] = float(sys.argv[2])
json.dump(s, open(p, "w"), indent=1)
PY
  ( cd $X && XPURT_CPSAT_WORKERS=1 XPURT_CPSAT_PYTHON=/scratch2/dima/k3_rt/venv/bin/python XPURT_GEN_ROOT=$G \
    XPURT_CODEGEN_CONTRACT=/scratch2/dima/k3_mmkopt/work/contract_k3ir_mm.json \
    /scratch2/dima/k3_rt/venv/bin/python scripts/run_xpurt_schedule.py --networks-json $TMP/$NAME.json --solver cpsat \
    --time-limit ${TL:-120} --profiled > $O/${SR}_$tag.log 2>&1 ); echo "$SR $tag rc=$?"
  S=$X/schedules/scheduled_${NAME}_cpsat_profiled.json; [ -f $S ] && cp $S $O/${SR}_$tag.json
  rm -rf $TMP $X/schedules/scheduled_${NAME}_* $X/plots/${NAME}_*
done
