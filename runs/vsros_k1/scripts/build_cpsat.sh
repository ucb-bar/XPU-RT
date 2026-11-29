#!/bin/bash
# PREDECLARE A3 (supersedes A2): PRIMARY arm "XPU-RT (CP-SAT warm-best)": solve + walker build for one cell (A1 spec, same walker path).
#   build_cpsat.sh <family> <config>
# Solve: run_xpurt_schedule.py --solver cpsat --cpsat-time-limit 120 --profiled --core-time-price auto,
#   env XPURT_CPSAT_WARM=best XPURT_CPSAT_FALLBACK=hint XPURT_CPSAT_WORKERS=4 XPURT_CPSAT_PYTHON=<venv> (vsros-k3 00de2e8 + 4523270, cherry-picked).
# Solves take the study-wide /scratch2/dima/vsros_sweep/.solve_lock (one heavy solve at a time on garden).
# Walker builds use their own out-root (build/k1_xpurt_cp) so they never race the declared arm's builds.
# A4: XPURT_CPSAT_FALLBACK=hint (XPU-RT 1f659a1): no schedule within the cap -> the warm-start hint.
# Still no schedule -> "NO_SCHEDULE".
set -uo pipefail
source /scratch2/dima/vsros_sweep/k1/env.sh
FAM=$1; CFG=$2; CELL=k1v_${FAM}_${CFG}
SPEC=$XPURT_ROOT/data/toplevel/vsros_k1/networks_$CELL.json
B=$VS/bins/$CELL; mkdir -p $B $VS/logs/build
LOG=$VS/logs/build/${CELL}_cpsat.log
MODELS=$($PY -c "import json;print(','.join(json.load(open('$SPEC'))['networks']))")
cd $XPURT_ROOT
if [ ! -s $B/sched_${CELL}_cpsat.json ]; then
  : > $LOG; STAMP=$(mktemp); rm -f $XPURT_ROOT/schedules/scheduled_networks_${CELL}_cpsat_profiled.json
  XPURT_CPSAT_WARM=best XPURT_CPSAT_FALLBACK=hint XPURT_CPSAT_WORKERS=4 XPURT_CPSAT_PYTHON=$PY OMP_NUM_THREADS=4 flock /scratch2/dima/vsros_sweep/.solve_lock timeout ${CPSAT_WALL:-3600} nice -n 5 $PY scripts/run_xpurt_schedule.py \
      --networks-json $SPEC --solver cpsat --cpsat-time-limit 120 --profiled --core-time-price auto >> $LOG 2>&1
  rc=$?
  S=schedules/scheduled_networks_${CELL}_cpsat_profiled.json
  rm -f plots/networks_${CELL}_cpsat_profiled*.png
  if [ $rc != 0 ] || [ ! -s $S ] || [ ! $S -nt $STAMP ]; then echo "$CELL NO_SCHEDULE (rc=$rc)"; echo NO_SCHEDULE > $B/cpsat_status.txt; exit 3; fi
  cp $S $B/sched_${CELL}_cpsat.json
  # A4 solve_status: fallback if any pass fell back to the hint, else the last CP-SAT status
  if grep -q "FALLBACK to the hint" $LOG; then echo fallback; else grep -o "cpsat status=[A-Z_]*" $LOG | tail -1 | cut -d= -f2; fi > $B/cpsat_solve_status.txt
fi
cd $MB_ROOT
STG=""; for m in ${MODELS//,/ }; do STG="$STG --staged-ir $m:$MB_ROOT/build/k1/$m/int8"; done
MB_XPURT_BUILD_ONLY=1 timeout 3600 bash scripts/run_xpurt_k1.sh --schedule $B/sched_${CELL}_cpsat.json \
    --models $MODELS --backends rvv_x60,rvv_x60 --quant int8 --jobs 8 --out-root build/k1_xpurt_cp $STG >> $LOG 2>&1 \
    || { echo "$CELL CPSAT_BUILD_FAIL"; tail -8 $LOG; exit 1; }
cp $MB_ROOT/build/k1_xpurt_cp/_build/sched_${CELL}_cpsat/xpurt_harness $B/xpurtcp_$CELL
rm -rf $MB_ROOT/build/k1_xpurt_cp/_build/sched_${CELL}_cpsat
md5sum $B/xpurtcp_$CELL $B/sched_${CELL}_cpsat.json > $B/xpurtcp_md5.txt
echo OK > $B/cpsat_status.txt
echo "$CELL CPSAT_BUILT pred_makespan=$($PY -c "import json;print(round(json.load(open('$B/sched_${CELL}_cpsat.json'))['metadata']['makespan'],3))")"
