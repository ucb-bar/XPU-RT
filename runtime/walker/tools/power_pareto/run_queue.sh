#!/bin/bash
# garden: run_queue.sh TAG... : submit already written jobs one after another (each waits for the previous), then analyse
# each harness run (ep_* tags: code/ep_analyze.py TAG FAMILY). Log: logs/queue_<first tag>.log
W=/scratch2/dima/power_pareto
for T in "$@"; do
  VQ_TIMEOUT=${VQ_TIMEOUT:-600} $W/scripts/sub.sh $T > $W/logs/$T.sub 2>&1; echo "$(date -Is) $(tail -1 $W/logs/$T.sub)"
  case $T in ep_*) F=$(echo $T | sed 's/^ep_//; s/_[a-z]$//'); python3 $W/code/ep_analyze.py $T $F 2>&1 | head -3;; esac
done
