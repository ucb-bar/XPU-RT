#!/bin/bash
# job.sh <tag> <n_plan_servers> <port0> <map: none|emc|mini> <isaac_hybrid.py args...>: copy of Dima's
# isaac_hybrid/jobs/job.sh with env paths. One Isaac job with its own plan servers (ports port0..) and map server
# (port0+90) if needed; result $OUT/res/<tag>.json, log $OUT/logs/<tag>.log; skips if the result exists.
TAG=$1; NS=$2; P0=$3; MAP=$4; shift 4
mkdir -p $OUT/res $OUT/logs $OUT/media $OUT/traj
[ -f $OUT/res/$TAG.json ] && { echo "skip $TAG"; exit 0; }
MP=""; [ "$MAP" != none ] && MP=$((P0+90))
PIDS=$(bash $(dirname $0)/servers.sh $NS $P0 $MP $MAP)
echo "$(date -u +%T) START $TAG ns=$NS p0=$P0 map=$MAP planner=${PLANNER:-mjx} $*" >> $OUT/progress.log
cd $RISKYBIRD_SIM
timeout ${JOB_TIMEOUT:-14400} $ISAAC_PY scripts/loco_hybrid/isaac_hybrid.py --headless --servers $NS --port $P0 --map_port $((P0+90)) "$@" --out $OUT/res/$TAG.json > $OUT/logs/$TAG.log 2>&1
rc=$?
kill $PIDS 2>/dev/null
echo "$(date -u +%T) END $TAG rc=$rc $(grep -o '"res": .*' $OUT/logs/$TAG.log | tail -1 | cut -c1-400)" >> $OUT/progress.log
