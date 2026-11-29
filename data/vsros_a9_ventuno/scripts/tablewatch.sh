#!/bin/bash
# writes walker/FAM.table for every finished CP-SAT solve (schedule saved in the solve log) that has none yet
A=/scratch2/dima/vsros_sweep/a9_ventuno; export VQ_A9=1 PATH=/usr/local/bin:/usr/bin:/bin
while true; do
  left=0
  for f in 3net control_mix depth_contended perception_heavy saturation scale_ladder tight_loop_hot legged_nav; do
    [ -f $A/walker/$f.table ] && continue; left=1
    S=$A/xpurt/schedules/scheduled_specs_a9_a9vq_${f}_cpsat_profiled.json
    if [ -f $S ] && grep -q "Scheduled JSON saved" $A/solve/$f/solve.log 2>/dev/null; then
      cp $S $A/solve/$f/sched.json && /scratch2/dima/k3_rt/venv/bin/python $A/scripts/mk_a9.py table $f $A/solve/$f/sched.json > /dev/null \
        && echo "[$f] $(grep -E 'cpsat status=|FALLBACK to the hint' $A/solve/$f/solve.log | tail -1 | cut -c1-100) -> walker/$f.table $(date -Is)"
    fi
  done
  [ $left = 0 ] && break; sleep 20
done
echo TABLES_DONE
