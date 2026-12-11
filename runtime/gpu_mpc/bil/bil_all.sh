#!/bin/bash
# host: the scored board-in-the-loop sessions, sequential (one arbiter job each): 3 cells x {m2, m3v3} x keep-warm {0, 30 ms}
W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_integ
GP="17=0.10,18=0.27,63=1,64=40,65=0.02,66=1.0"
for CELL in rubble:0.5 stairs:0.3 rough:1.0; do for CFG in m2 m3v3; do for KW in 0 30; do
  $W/scripts/bil_scored.sh $CFG $KW $CELL "$GP"
done; done; done
