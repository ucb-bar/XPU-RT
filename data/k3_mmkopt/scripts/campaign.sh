#!/bin/bash
# campaign.sh (k3_mmkopt): board runs, 3 x 30 s per arm, interleaved by repetition; SCHED_OTHER arms, then the FIFO
# arms (k3_rt_run.sh). Resume-safe: finished runs skip.
cd /scratch2/dima/k3_mmkopt
scripts/sync.sh
for r in 1 2 3; do for sr in Ad Bd C2d Ar Br C2r; do
  for a in w_${sr}_int1 w_${sr}_int0 w_${sr}_iso1 r_${sr}_c1 r_${sr}_fixed; do
    [ -f board/up/rounds/${a}_$r.sh ] && scripts/runone.sh ${a}_$r; done; done; done
for r in 1 2 3; do for sr in Ad Bd C2d Ar Br C2r; do
  for a in w_${sr}_fint1 w_${sr}_fint0 w_${sr}_fiso1; do
    [ -f board/up/rounds/${a}_$r.sh ] && scripts/runone.sh ${a}_$r; done; done; done
python3 scripts/report.py --md results/board_table.md > /dev/null
echo CAMPAIGN_DONE
