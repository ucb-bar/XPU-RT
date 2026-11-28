#!/bin/bash
# campaign.sh: PLAN.md board runs, interleaved by repetition; resume-safe
cd /scratch2/dima/xpurt_memctn
for r in 1 2 3; do for sr in Ad Bd C2d Ar Br C2r; do
  for a in w_${sr}_fmc1 w_${sr}_fint1 r_${sr}_c1; do
    [ -f board/up/rounds/${a}_$r.sh ] && scripts/runone.sh ${a}_$r; done; done; done
echo CAMPAIGN_DONE
