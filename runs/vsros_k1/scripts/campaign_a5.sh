#!/bin/bash
# A5: per cell, relink the ROS 2 binary (harness with the no-affinity mode) and run 5 blocks of
# (CP-SAT warm-best XPU-RT + default ROS 2), arm order alternating.
cd /scratch2/dima/vsros_sweep/k1
for c in "$@"; do f=${c%%:*}; g=${c##*:}
  scripts/build_cell.sh $f $g || { echo "$c BUILD_FAILED"; continue; }
  ARMS="cpsat rosdef" scripts/run_cell.sh $f $g || echo "$c RUN_FAILED"
done
echo A5_DONE
