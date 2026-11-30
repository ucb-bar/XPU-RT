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
FAM=$1; CFG=$2; CELL=${PFX:-k1v}_${FAM}_${CFG}
SPEC=$XPURT_ROOT/data/toplevel/vsros_k1/networks_$CELL.json
# Q366 hold: depth_contended cells are not solved or run while $VS/HOLD_depth_contended exists (the period rule for the
# infeasible FastDepth-224 cell is undecided).
case $FAM in depth_contended) [ -f $VS/HOLD_depth_contended ] && [ "${DEPTH_OK:-0}" != 1 ] && { echo "$CELL HELD (Q366 undecided)"; exit 3; };; esac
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
# serialise walker builds between concurrent queues (shared build/k1_xpurt_cp/<model> codegen dirs)
exec 8>$VS/.k1_build_lock; flock 8
STG=""; for m in ${MODELS//,/ }; do STG="$STG --staged-ir $m:$MB_ROOT/build/${STAGE:-k1}/$m/int8"; done
# A16: STATIC=1 builds the static-program walker (XPURT_WALKER=static, XPURT_HYPER_MS = the cell horizon ->
# --static-cyclic), twice when the cell has mlp_control-family networks: lanes on (S8 + S8c, XPURT_STATIC_LANES=
# <mlp nets>:1, XPURT_STATIC_LANE_SINGLE=1) -> xpurtcpl_<cell>, then lanes off -> xpurtcp_<cell> (the kept _build).
# Run-time: XPURT_RT_PRIO=0 (K1 SCHED_OTHER rule; set by run_cell.sh). Without STATIC: main's dynamic generator.
WENV=()
if [ "${STATIC:-0}" = 1 ]; then
  H=$($PY -c "import json;print(json.load(open('$SPEC'))['horizon_ms'])")
  WENV=(XPURT_WALKER=static XPURT_HYPER_MS=$H)
  LANES=$(for m in ${MODELS//,/ }; do case $m in mlp_control*) echo -n "${L:+,}$m:1"; L=1;; esac; done)
  if [ -n "$LANES" ]; then
    env MB_XPURT_BUILD_ONLY=1 "${WENV[@]}" XPURT_STATIC_LANES=$LANES XPURT_STATIC_LANE_SINGLE=1 timeout 3600 bash scripts/run_xpurt_k1.sh \
        --schedule $B/sched_${CELL}_cpsat.json --models $MODELS --backends rvv_x60,rvv_x60 --quant int8 --jobs 8 \
        --out-root build/k1_xpurt_cp $STG >> $LOG 2>&1 || { echo "$CELL CPSAT_LANES_BUILD_FAIL"; tail -8 $LOG; exit 1; }
    cp $MB_ROOT/build/k1_xpurt_cp/_build/sched_${CELL}_cpsat/xpurt_harness $B/xpurtcpl_$CELL; echo "$LANES" > $B/lanes.txt
  else rm -f $B/xpurtcpl_$CELL $B/lanes.txt; fi
fi
env MB_XPURT_BUILD_ONLY=1 "${WENV[@]}" timeout 3600 bash scripts/run_xpurt_k1.sh --schedule $B/sched_${CELL}_cpsat.json \
    --models $MODELS --backends rvv_x60,rvv_x60 --quant int8 --jobs 8 --out-root build/k1_xpurt_cp $STG >> $LOG 2>&1 \
    || { echo "$CELL CPSAT_BUILD_FAIL"; tail -8 $LOG; exit 1; }
cp $MB_ROOT/build/k1_xpurt_cp/_build/sched_${CELL}_cpsat/xpurt_harness $B/xpurtcp_$CELL
[ "${STATIC:-0}" = 1 ] && echo static > $B/walker.txt || echo dynamic > $B/walker.txt
[ "${KEEP_BUILD:-0}" = 1 ] || rm -rf $MB_ROOT/build/k1_xpurt_cp/_build/sched_${CELL}_cpsat
md5sum $B/xpurtcp_$CELL $( [ -f $B/xpurtcpl_$CELL ] && echo $B/xpurtcpl_$CELL ) $B/sched_${CELL}_cpsat.json > $B/xpurtcp_md5.txt
echo OK > $B/cpsat_status.txt
echo "$CELL CPSAT_BUILT pred_makespan=$($PY -c "import json;print(round(json.load(open('$B/sched_${CELL}_cpsat.json'))['metadata']['makespan'],3))")"
