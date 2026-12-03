#!/bin/bash
# gantt_run.sh [ARB] [SEED]: one traced course arm with the MPC and the map on the K3 (k3board, map k3) in its own short
# session, then plot_loco_gantt.py on it (env 1, the video env). Tag course_<ARB>_s<SEED>_k3board_mapk3_gantt.
J=$(dirname $0); A=${ARBITER:-arbiter}; arb=${1:-proactive_la2}; s=${2:-0}
T=course_${arb}_s${s}_k3board_mapk3_gantt
ID=$(bash $J/../board_k3/submit_serve.sh ${K3_SESSION_S:-2400} | grep -o "queued [0-9a-f]*" | cut -d' ' -f2)
echo "$(date -u +%T) K3 session $ID (gantt)" >> $OUT/progress.log
until $A tail $ID 2>/dev/null | grep -q "SERVING on"; do $A tail $ID 2>/dev/null | grep -q "exit=" && { echo "session $ID ended early" >> $OUT/progress.log; exit 1; }; sleep 5; done
export PLANNER=k3 GMPC_THREADS=8 GMPC_K3_PINS="0,1,2,3,4,5,6,7"
bash $J/job.sh $T 1 19000 k3 --scenario course --levels 5 --num_envs 3 --physics rigid --gravel_physics static --modes v4 --map mini \
  --map_delay 1 --lat k3board $FT3 --seed $s --settle_cache $OUT/cache/course_s$s.npz --arb $arb --video $OUT/media/$T.mp4 --video_env 1
touch $GMPC_K3_SOCK.stop; sleep 10
$A tail -n 10000000 $ID > $OUT/logs/k3session_$ID.log 2>&1
$CTRL_PY $J/../tools/plot_loco_gantt.py --res $OUT/res/$T.json --trace $OUT/logs/k3session_$ID.log --out $OUT/media/$T.gantt.png --env 1 \
  --title "$T: MPC + map on the K3 (board in the loop), student modelled"
echo "$(date -u +%T) GANTT_DONE $T" >> $OUT/progress.log
