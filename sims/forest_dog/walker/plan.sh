#!/bin/bash
# plan.sh: after the profiling job, turn the walker traces into the scheduler's profile tree ($VQ_WALKER/gen), write the
# two specs (spec.py), solve each with the XPU-RT scheduler (auto picker, core-time price auto) and write the three
# walker tables (mk_tables.py) into the kit.
set -e
H=$(cd "$(dirname "$0")" && pwd); XPU=$(cd $H/../../.. && pwd)
: ${VQ_WALKER:?} ${VQ_TOOLS:?} ${XPURT_PY:?}
W=$VQ_WALKER; P=$W/stage/tabs/prof
python3 $VQ_TOOLS/vq_tools.py profparse $P/prof_clipseg_H1.txt,$P/prof_da2_H1.txt,$P/prof_viplanner_H1.txt,$P/prof_yolo_H1.txt \
  $W/out/out/prof --out $W/prof_iso.json
rm -rf $W/gen && python3 $VQ_TOOLS/vq_tools.py gen $W/prof_iso.json --out $W/gen
python3 $H/spec.py $W
for s in forest_dog_vq forest_dog_vq_y10; do
  ( cd $XPU && XPURT_UNSUPPORTED_PENALTY_MS=100000 OMP_NUM_THREADS=1 XPURT_GEN_ROOT=$W/gen \
      XPURT_CODEGEN_CONTRACT=$XPU/data/k3_mmkopt/contract_k3ir_mm.json $XPURT_PY scripts/run_xpurt_schedule.py \
      --networks-json $W/$s.json --solver auto --time-limit 60 --profiled --core-time-price auto > $W/solve_$s.log 2>&1 ) \
    || { tail -20 $W/solve_$s.log; exit 1; }
  mv $XPU/schedules/scheduled_${s}_auto_profiled.json $W/sched_$s.json
  mv $XPU/plots/${s}_auto_profiled.png $W/sched_${s}_planned.png
  rm -f $XPU/schedules/scheduled_${s}_auto_profiled_*.json
  grep -E "auto: selected" $W/solve_$s.log
done
python3 $H/mk_tables.py $W
chmod -R a+rX $W/stage   # read by the arbiter job (run as another user)
