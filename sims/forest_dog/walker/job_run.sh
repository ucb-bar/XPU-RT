#!/bin/bash
# ARBITER JOB (qcom), queued by submit.sh run: stage the tables, then run every arm of $WALKER_ARMS (tables
# tabs/<arm>.table, models tabs/$WALKER_MODELS) $WALKER_REPS times, interleaved, and fetch traces to $VQ_WALKER/out (runs <arm>_r<k>).
set -uo pipefail
S="$ARBITER_SSH"; D=$VQ_WALKER_REMOTE; O=$VQ_WALKER/out
( cd $VQ_WALKER/stage && tar czf - tabs $(ls -d dlm 2>/dev/null) ) | $S "tar xzf - -C $D"
for r in $(seq 1 ${WALKER_REPS:-3}); do for arm in ${WALKER_ARMS:-baseline xpurt xpurt_y10}; do N=${arm}_r$r
  $S "cd $D && source $VQ_REMOTE_ENV && timeout 300 bin/xw_interp_vq mm --platform vq --models tabs/${WALKER_MODELS:-fd.models} --tables tabs/$arm.table --out out/$N --proxy-cpu ${WALKER_PROXY:-16:7,17:6,19:5,20:4} --fifo 20 --dump out/$N > out/$N.log 2>&1; echo $N rc=\$?; grep -E '^RESULT|WATCHDOG|rror' out/$N.log"
done; done
mkdir -p $O && $S "cd $D && tar czf - --exclude='out/prof.*' out" | tar xzf - -C $O && echo FETCHED
