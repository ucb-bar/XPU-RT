#!/bin/bash
# A2: CP-SAT solve + walker build for each fam:cfg, sequential (one heavy job at a time, 4 workers).
for c in "$@"; do /scratch2/dima/vsros_sweep/k1/scripts/build_cpsat.sh ${c%%:*} ${c##*:}; done
echo CPSAT_BUILD_DONE
