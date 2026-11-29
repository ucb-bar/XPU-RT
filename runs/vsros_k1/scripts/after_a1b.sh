#!/bin/bash
# Board queue after the restarted A1 campaign: A1 bimodal/quad, then the A3 primary arm
# (5 x (CP-SAT warm-best + fresh ROS 2)) for each cell as soon as its CP-SAT build is ready.
cd /scratch2/dima/vsros_sweep/k1
until grep -q CAMPAIGN_DONE <(sed -n '/restart2/,$p' logs/campaign.out); do sleep 30; done
grep -q "bimodal_quad RUN_DONE" logs/campaign.out || scripts/campaign.sh bimodal:quad >> logs/campaign.out 2>&1
TODO=""; for f in 3net control_mix depth_contended perception_heavy saturation scale_ladder tight_loop_hot bimodal; do for g in hetero quad; do TODO="$TODO $f:$g"; done; done
while [ -n "$(echo $TODO)" ]; do
  NEXT=""
  for c in $TODO; do
    f=${c%%:*}; g=${c##*:}; cell=k1v_${f}_$g; st=$(cat bins/$cell/cpsat_status.txt 2>/dev/null)
    if [ "$st" = OK ]; then
      scripts/build_cell.sh $f $g >> logs/campaign_cpsat.out 2>&1   # relink ROS on the board
      ARMS="cpsat ros" scripts/run_cell.sh $f $g >> logs/campaign_cpsat.out 2>&1
    elif [ "$st" = NO_SCHEDULE ]; then echo "$cell CPSAT NO_SCHEDULE" >> logs/campaign_cpsat.out
    elif grep -q CPSAT_BUILD_DONE logs/cpsat_build_all.out; then echo "$cell CPSAT not built ($st)" >> logs/campaign_cpsat.out
    else NEXT="$NEXT $c"; fi
  done
  TODO="$NEXT"; [ -n "$(echo $TODO)" ] && sleep 60
done
echo A2_DONE >> logs/campaign_cpsat.out
