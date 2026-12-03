#!/bin/bash
# garden: the board-in-the-loop campaign, one session at a time (each submitted only after the previous job ended);
# skips sessions that already have a result
W=/scratch2/dima/vq_integ2
for CELL in rubble_0.5 stairs_0.3 rough_1.0; do
  for C in m2_kw0 m2_kw30 m3v3_kw0 m3v3_kw30 v4m3_kw30 v4m3s_kw30 n512s_kw30; do T=${C}_$CELL
    [ -f $W/results/bil/$T.json ] && continue
    $W/scripts/bil_one.sh $T
  done
done
echo CAMPAIGN DONE $(date -Is)
