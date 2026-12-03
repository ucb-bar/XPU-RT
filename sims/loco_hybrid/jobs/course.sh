#!/bin/bash
# course.sh LAT [ARMS] [SEED]: the v4 course arms of Dima's v4.sh (modes v4, gmpc planner, ft3 2-pass student, EMC one
# tick late) with action latency LAT = ventuno | k3 | k3board, video of env 1 and trajectories. Needs
# $OUT/cache/course_s<SEED>.npz (settle). LAT=k3board: the plan server is the K3 (PLANNER=k3, session on $GMPC_K3_SOCK),
# one server on the 8 X100 cores shared by the 3 envs; otherwise 3 host gmpc servers (GMPC_THREADS 2), as v4.sh.
# CP = parallel Isaac jobs (default 2; k3board: 1, the board cores are the measurement). Tags course_<arm>_s<SEED>_<LAT>.
J=$(dirname $0); LAT=$1; ARMS=${2:-"proactive_la2 reactive_hold mpc student"}; s=${3:-0}
COMMON="--scenario course --levels 5 --num_envs 3 --physics rigid --gravel_physics static --modes v4 --map emc --map_delay 1 --lat $LAT $FT3"
slots() { while [ $(pgrep -u $USER -fc "scripts/loco_hybrid/isaac_hybrid.py") -ge ${CP:-2} ]; do sleep 20; done; }
if [ $LAT = k3board ]; then CP=1; export PLANNER=k3 GMPC_THREADS=8 GMPC_K3_PINS="0,1,2,3,4,5,6,7"; NSM=1
else export PLANNER=gmpc GMPC_THREADS=${GMPC_THREADS:-2}; NSM=3; fi
port=$((9100 + 1000 * $(echo "ventuno k3 k3board" | tr ' ' '\n' | grep -n "^$LAT$" | cut -d: -f1)))
for arb in $ARMS; do
  NS=$NSM; [ $arb = student ] && NS=0
  T=course_${arb}_s${s}_${LAT}
  slots; bash $J/job.sh $T $NS $port emc $COMMON --seed $s --settle_cache $OUT/cache/course_s$s.npz --arb $arb \
    --video $OUT/media/$T.mp4 --video_env 1 --save_traj $OUT/traj/$T.npz &
  port=$((port+100)); sleep 30
done
wait
echo "$(date -u +%T) COURSE_${LAT}_DONE" >> $OUT/progress.log
