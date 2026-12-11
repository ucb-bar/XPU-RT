#!/bin/bash
# course_k3board.sh [ARMS] [SEED]: open a K3 session (gmpc_serve + emap_serve), run the course arms with the MPC on the
# K3 (course2.sh k3board emc), then the MPC and the map on the K3 (course2.sh k3board k3), close the session (the board
# is held only while these run). Default arms: the MPC-using v4 arms (the student arm has no board term).
J=$(dirname $0); A=${ARBITER:-arbiter}
ARMS=${1:-"proactive_la2 reactive_hold mpc"}
ID=$(bash $J/../board_k3/submit_serve.sh ${K3_SESSION_S:-5400} | grep -o "queued [0-9a-f]*" | cut -d' ' -f2)
echo "$(date -u +%T) K3 session $ID" >> $OUT/progress.log
until $A tail $ID 2>/dev/null | grep -q "SERVING on"; do $A tail $ID 2>/dev/null | grep -q "exit=" && { echo "session $ID ended early" >> $OUT/progress.log; exit 1; }; sleep 5; done
MAB_DEV=cpu bash $J/../tools/mab.sh k3board "--backend k3 --sock $EMAP_K3_SOCK --cpus $EMAP_K3_CPUS --threads $EMAP_K3_THREADS" >> $OUT/logs/mab_k3board.out 2>&1
bash $J/course2.sh k3board emc "$ARMS" ${2:-0}
bash $J/course2.sh k3board k3 "${K3MAP_ARMS:-proactive_la2 mpc}" ${2:-0}
touch $GMPC_K3_SOCK.stop
$A tail -n 10000000 $ID > $OUT/logs/k3session_$ID.log 2>&1
