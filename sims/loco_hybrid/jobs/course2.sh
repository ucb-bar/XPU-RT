#!/bin/bash
# course2.sh LAT [MAP] [ARMS] [SEED]: course.sh with the map choice: MAP = emc (host elevation_mapping_cupy, as v4.sh) |
# mini (host MiniMap, torch) | k3 (MiniMap port on the K3: emap_serve, session up). LAT = ventuno | k3 | k3board (MPC
# on the K3, session up). Tags course_<arm>_s<SEED>_<LAT>[_map<MAP>]. A job is counted once (its timeout wrapper);
# CP (default 2) parallel jobs, 1 when the board is used (its cores are the measurement).
J=$(dirname $0); LAT=$1; MAP=${2:-emc}; ARMS=${3:-"proactive_la2 reactive_hold mpc student"}; s=${4:-0}
IMAP=$MAP; [ $MAP = k3 ] && IMAP=mini
COMMON="--scenario course --levels 5 --num_envs 3 --physics rigid --gravel_physics static --modes v4 --map $IMAP --map_delay 1 --lat $LAT $FT3"
if [ $LAT = k3board ]; then export PLANNER=k3 GMPC_THREADS=8 GMPC_K3_PINS="0,1,2,3,4,5,6,7"; NSM=1
else export PLANNER=gmpc GMPC_THREADS=${GMPC_THREADS:-2}; NSM=3; fi
{ [ $LAT = k3board ] || [ $MAP = k3 ]; } && CP=1
slots() { while [ $(pgrep -u $USER -fc "^timeout .*isaac_hybrid.py") -ge ${CP:-2} ]; do sleep 20; done; }
SUF=""; [ $MAP != emc ] && SUF=_map$MAP
port=$((14100 + 1000 * $(echo "ventuno k3 k3board" | tr ' ' '\n' | grep -n "^$LAT$" | cut -d: -f1) + 300 * $(echo "emc mini k3" | tr ' ' '\n' | grep -n "^$MAP$" | cut -d: -f1)))
for arb in $ARMS; do
  NS=$NSM; [ $arb = student ] && NS=0
  T=course_${arb}_s${s}_${LAT}${SUF}
  slots; bash $J/job.sh $T $NS $port $MAP $COMMON --seed $s --settle_cache $OUT/cache/course_s$s.npz --arb $arb \
    --video $OUT/media/$T.mp4 --video_env 1 --save_traj $OUT/traj/$T.npz &
  port=$((port+50)); sleep 30
done
wait
echo "$(date -u +%T) COURSE2_${LAT}_${MAP}_DONE" >> $OUT/progress.log
