#!/bin/bash
# Solve one cell ahead of the campaign (same command as build_cell.sh); build_cell.sh then reuses it.
source /scratch2/dima/vsros_sweep/k1/env.sh
CELL=k1v_$1_$2; B=$VS/bins/$CELL; mkdir -p $B $VS/logs/build
cd $XPURT_ROOT
OMP_NUM_THREADS=4 timeout 1800 nice -n 5 $PY scripts/run_xpurt_schedule.py --networks-json $XPURT_ROOT/data/toplevel/vsros_k1/networks_$CELL.json \
  --solver auto --time-limit 120 --profiled --core-time-price auto > $VS/logs/build/${CELL}_solve.log 2>&1 \
  && cp schedules/scheduled_networks_${CELL}_auto_profiled.json $B/sched_$CELL.json && rm -f plots/networks_${CELL}_auto_profiled*.png && echo "$CELL PRESOLVED"
