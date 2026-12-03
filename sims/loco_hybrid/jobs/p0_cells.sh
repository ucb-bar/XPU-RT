#!/bin/bash
# p0_cells.sh: Phase 0 reproduction of Dima's iso_stu_hf and iso_V4G_hf (v4.sh) on this machine.
J=$(dirname $0)
CELLS="--scenario hfgrid --cells stairs:0.3,rough:1.0,rubble:0.5 --seeds 0,1,2"
bash $J/job.sh iso_stu_hf 0 6200 none $CELLS --arb student --map grid
PLANNER=gmpc GMPC_THREADS=${GMPC_THREADS:-2} bash $J/job.sh iso_V4G_hf 9 8000 none $CELLS --arb fixed --cfg N256_H25_D4_w --map grid
echo "$(date -u +%T) P0_CELLS_DONE" >> $OUT/progress.log
