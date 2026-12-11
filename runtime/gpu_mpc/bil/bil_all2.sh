#!/bin/bash
# host: remaining scored board-in-the-loop sessions (sequential, one arbiter job each); skips sessions with results
W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_integ
GP="17=0.10,18=0.27,63=1,64=40,65=0.02,66=1.0"
GW="$GP,31=-0.7,32=0.7,33=-0.3,34=2.4,35=-2.75,36=-0.95"
for CELL in rubble:0.5 stairs:0.3 rough:1.0; do
  for X in "m2 0" "m2 30" "m3v3 0" "m3v3 30" "v4m3 30"; do set -- $X; CFG=$1; KW=$2; TAG=${CFG}_kw${KW}_${CELL/:/_}
    [ -f $W/results/bil/$TAG.json ] && continue
    P=$GP; [ $CFG = v4m3 ] && P=$GW
    $W/scripts/bil_scored.sh $CFG $KW $CELL "$P"
  done
done
