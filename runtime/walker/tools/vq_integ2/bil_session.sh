#!/bin/bash
# ARBITER JOB (qcom, vq-integ2): one board-in-the-loop session (as vq-integ's, fresh paths): relays ONE client connection on
# the unix socket $BIL_SOCK (mode 666) to the walker on the board (bil_remote.sh); ends when the client disconnects, then
# fetches the walker log and its per-entry trace (OUT.0.csv: the session's Gantt). Env (in the job file): BIL_SOCK BIL_TABLE
# BIL_MODEL BIL_MODELS BIL_KW BIL_P BIL_TAG BIL_BIN.
set -u
W=/scratch2/dima/vq_integ2; D=/home/arduino/dima_vq_integ2
[ -e $BIL_SOCK ] && { echo "socket $BIL_SOCK exists (another session?)"; exit 3; }
echo "SERVING on $BIL_SOCK $(date -Is) table=$BIL_TABLE model=$BIL_MODEL models=$BIL_MODELS keepwarm_ms=$BIL_KW bin=$BIL_BIN"
socat UNIX-LISTEN:$BIL_SOCK,mode=666 EXEC:$W/scripts/bil_remote.sh
echo "SESSION ENDED $(date -Is)"
for i in $(seq 30); do $ARBITER_SSH "grep -q \"^RESULT mm\" $D/out/bil/$BIL_TAG.log" && break; sleep 1; done
umask 000
$ARBITER_SSH "cd $D/out/bil && grep -E 'GMPCSERVE|GMPCMODEL|GMPCPARAMS|^RESULT|GMPCSTAT|POWER|HTPBUSY|WATCHDOG|rror' $BIL_TAG.log >&2; tar -cf - $BIL_TAG.log $BIL_TAG.*.csv" > $W/xfer/bil_$BIL_TAG.tar
