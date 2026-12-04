#!/bin/bash
# ARBITER JOB (qcom, vq-integ): one board-in-the-loop session. Relays ONE client connection on the unix socket $BIL_SOCK
# (mode 666) to the walker on the board (bil_remote.sh); ends when the client disconnects, then fetches the walker log
# and trace. Env (written into the job file): BIL_SOCK BIL_TABLE BIL_MODEL BIL_KW BIL_P BIL_TAG.
set -u
W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_integ; D=/home/arduino/xpurt_vq_integ
rm -f $BIL_SOCK
echo "SERVING on $BIL_SOCK $(date -Is) table=$BIL_TABLE model=$BIL_MODEL keepwarm_ms=$BIL_KW"
socat UNIX-LISTEN:$BIL_SOCK,mode=666 EXEC:$W/scripts/bil_remote.sh
rm -f $BIL_SOCK
echo "SESSION ENDED $(date -Is)"
for i in $(seq 8); do $ARBITER_SSH "grep -q \"^RESULT mm\" $D/out/bil/$BIL_TAG.log" && break; sleep 1; done
$ARBITER_SSH "cd $D/out/bil && grep -E 'GMPCSERVE|GMPCMODEL|GMPCPARAMS|^RESULT|GMPCSTAT|POWER|HTPBUSY|WATCHDOG|rror' $BIL_TAG.log >&2; tar -cf - $BIL_TAG.log $BIL_TAG.0.csv" > $W/xfer/bil_$BIL_TAG.tar
