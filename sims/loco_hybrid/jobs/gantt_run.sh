#!/bin/bash
# gantt_run.sh [ARB] [SEED]: one traced course run of ONE env (one robot on the board, as the forest Gantt) with the MPC
# and the map on the K3 (k3board, map k3) in its own short session, then plot_loco_gantt.py. Needs the 1-env settle cache
# $OUT/cache/course1_s<SEED>.npz (made here if missing). Tag course1_<ARB>_s<SEED>_k3board_mapk3_gantt.
J=$(dirname $0); A=${ARBITER:-arbiter}; arb=${1:-proactive_la2}; s=${2:-0}
T=course1_${arb}_s${s}_k3board_mapk3_gantt; C=$OUT/cache/course1_s$s.npz
[ -f $C ] || bash $J/job.sh settle_course1_s$s 0 19500 none --scenario course --levels 5 --num_envs 1 --physics rigid --gravel_physics rigid \
  --seed $s --settle_cache $C --arb student --max_s 0.1
ID=$(bash $J/../board_k3/submit_serve.sh ${K3_SESSION_S:-2400} | grep -o "queued [0-9a-f]*" | cut -d' ' -f2)
echo "$(date -u +%T) K3 session $ID (gantt)" >> $OUT/progress.log
until $A tail $ID 2>/dev/null | grep -q "SERVING on"; do $A tail $ID 2>/dev/null | grep -q "exit=" && { echo "session $ID ended early" >> $OUT/progress.log; exit 1; }; sleep 5; done
export PLANNER=k3 GMPC_THREADS=8 GMPC_K3_PINS="0,1,2,3,4,5,6,7"
bash $J/job.sh $T 1 19000 k3 --scenario course --levels 5 --num_envs 1 --physics rigid --gravel_physics static --modes v4 --map mini \
  --map_delay 1 --lat k3board $FT3 --seed $s --settle_cache $C --arb $arb --video $OUT/media/$T.mp4 --video_env 0
touch $GMPC_K3_SOCK.stop; sleep 10
$A tail -n 10000000 $ID > $OUT/logs/k3session_$ID.log 2>&1
$CTRL_PY $J/../tools/plot_loco_gantt.py --res $OUT/res/$T.json --trace $OUT/logs/k3session_$ID.log --out $OUT/media/$T.gantt.png --env 0 \
  --t0 ${GANTT_T0:-1.0} --win ${GANTT_WIN:-3.0}
echo "$(date -u +%T) GANTT_DONE $T" >> $OUT/progress.log
