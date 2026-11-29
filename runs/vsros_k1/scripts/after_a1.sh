#!/bin/bash
# Board queue after the restarted A1 campaign: A1 bimodal/quad, then the A2 CP-SAT arm (5 x (CP-SAT + fresh ROS 2)).
cd /scratch2/dima/vsros_sweep/k1
until grep -q CAMPAIGN_DONE <(sed -n '/restart2/,$p' logs/campaign.out); do sleep 30; done
scripts/campaign.sh bimodal:quad >> logs/campaign.out 2>&1
until grep -q CPSAT_BUILD_DONE logs/cpsat_build_all.out; do sleep 30; done
for f in 3net control_mix depth_contended perception_heavy saturation scale_ladder tight_loop_hot bimodal; do for g in hetero quad; do
  c=k1v_${f}_$g
  if [ "$(cat bins/$c/cpsat_status.txt 2>/dev/null)" = OK ]; then
    scripts/build_cell.sh $f $g >> logs/campaign_cpsat.out 2>&1   # relink ROS on the board (run_cell removes it)
    ARMS="cpsat ros" scripts/run_cell.sh $f $g >> logs/campaign_cpsat.out 2>&1
  else echo "$c CPSAT $(cat bins/$c/cpsat_status.txt 2>/dev/null || echo missing)" >> logs/campaign_cpsat.out; fi
done; done
echo A2_DONE >> logs/campaign_cpsat.out
