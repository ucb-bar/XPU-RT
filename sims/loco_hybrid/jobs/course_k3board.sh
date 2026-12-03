#!/bin/bash
# course_k3board.sh [ARMS] [SEED]: open a K3 session, run course.sh k3board, close the session (the board is held only
# while the arms run). Default arms: the MPC-using v4 arms (the student arm has no board term).
J=$(dirname $0); A=${ARBITER:-arbiter}
ARMS=${1:-"proactive_la2 reactive_hold mpc"}
ID=$(bash $J/../board_k3/submit_serve.sh ${K3_SESSION_S:-5400} | grep -o "queued [0-9a-f]*" | cut -d' ' -f2)
echo "$(date -u +%T) K3 session $ID" >> $OUT/progress.log
until $A tail $ID 2>/dev/null | grep -q "SERVING on"; do $A tail $ID 2>/dev/null | grep -q "exit=" && { echo "session $ID ended early" >> $OUT/progress.log; exit 1; }; sleep 5; done
bash $J/course.sh k3board "$ARMS" ${2:-0}
touch $GMPC_K3_SOCK.stop
$A tail $ID > $OUT/logs/k3session_$ID.log 2>&1
