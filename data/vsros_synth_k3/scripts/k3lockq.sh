#!/bin/bash
source /scratch2/dima/vsros_sweep/k3_synth/scripts/sshopts.sh
# k3lockq.sh TAG 'remote command' -- one locked board hold (garden queue /scratch2/dima/mb_k3_ports/.board_queue, then
# /root/dima_k3.lock on the board), idle checks before and after; output in logs/TAG.{log,idle,idle_after}; remote
# command runs in /root/dima_k3_vsros_synth. After releasing both locks, if anyone waits on either lock, sleeps as
# long as the hold (outside the queue lock, so the waiter gets the board).
TAG=$1; shift
L=/scratch2/dima/vsros_sweep/k3_synth/logs; mkdir -p $L
K3=root@10.0.3.2; D=/root/dima_k3_vsros_synth
if [ -z "$K3LOCK_INNER" ]; then
  env K3LOCK_INNER=1 flock /scratch2/dima/mb_k3_ports/.board_queue "$0" "$TAG" "$@"; rc=$?
  hold=$(cat $L/$TAG.hold 2>/dev/null || echo 0)
  w=$(ssh $SSHO $K3 'pgrep -fc "^flock /root/dima_k3[.]lock"' 2>/dev/null)
  q=$(pgrep -fa "flock /scratch2/dima/mb_k3_ports/[.]board_queue" | grep -vc -- "$TAG")
  if [ "${w:-0}" -gt 0 ] || [ "${q:-0}" -gt 0 ]; then echo "  others waiting (board ${w:-0}, queue ${q:-0}): sleeping ${hold}s"; sleep $hold; fi
  exit $rc
fi
ok=0
for i in $(seq 40); do
  ssh $SSHO $K3 "export PATH=/usr/local/bin:/usr/bin:/bin; flock /root/dima_k3.lock $D/idle.sh" > $L/$TAG.idle 2>&1 && { ok=1; break; }
  sleep 30
done
[ $ok = 1 ] || { echo "$TAG SKIPPED: board busy"; echo 0 > $L/$TAG.hold; exit 3; }
t0=$(date +%s)
ssh $SSHO $K3 "export PATH=/usr/local/bin:/usr/bin:/bin; flock /root/dima_k3.lock bash -c 'cd $D && $D/idle.sh > logs/$TAG.idle_pre 2>&1; $*; rc=\$?; $D/idle.sh > logs/$TAG.idle_post 2>&1; cat logs/$TAG.idle_pre logs/$TAG.idle_post >&2; exit \$rc'" > $L/$TAG.log 2> $L/$TAG.idle_after
rc=$?
t1=$(date +%s); hold=$((t1-t0)); echo $hold > $L/$TAG.hold
echo "$TAG rc=$rc hold_s=$hold"
echo "$TAG rc=$rc hold_s=$hold $(date +%FT%T)" >> $L/holds.txt
exit $rc
