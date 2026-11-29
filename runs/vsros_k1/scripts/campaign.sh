#!/bin/bash
# Reported campaign: for each cell, full build (solve reused, walker + ROS objects rebuilt, ROS link
# on the board), then run_cell.sh (5 interleaved blocks). Cells in family order, hetero then quad.
cd /scratch2/dima/vsros_sweep/k1
for c in "$@"; do
  f=${c%%:*}; g=${c##*:}
  scripts/build_cell.sh $f $g || { echo "$c BUILD_FAILED"; continue; }
  scripts/run_cell.sh $f $g || echo "$c RUN_FAILED"
done
echo CAMPAIGN_DONE
