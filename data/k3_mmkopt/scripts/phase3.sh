#!/bin/bash
# phase 3: interference-aware walker arms (SCHED_OTHER), then the FIFO walker arms via k3_rt_run.sh
cd /scratch2/dima/k3_mmkopt
until grep -q PHASE2_DONE logs/phase2.txt; do sleep 30; done
scripts/sync.sh
for r in 1 2 3; do for sr in Ad Bd C2d Ar Br C2r; do for a in w_${sr}_int1 w_${sr}_int0; do scripts/runone.sh ${a}_$r; done; done; done
for r in 1 2 3; do for sr in Ad Bd C2d Ar Br C2r; do for a in w_${sr}_fint1 w_${sr}_fint0 w_${sr}_fiso1; do scripts/runone.sh ${a}_$r; done; done; done
python3 scripts/report.py --md results/board_table.md > /dev/null
echo PHASE3_DONE
