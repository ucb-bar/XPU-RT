#!/bin/bash
source /scratch2/dima/vsros_sweep/k3_synth/scripts/sshopts.sh
# k3lock.sh TAG 'remote command'  -- one locked board hold (vsros_sweep k3_synth), per-CPU idle checks before and after; output in
# /scratch2/dima/k3_mmkopt/logs/TAG.{log,idle,idle_after}. Remote command runs in /root/dima_k3_mmkopt. Local queue
# shared with the session's other board agents (one waiter per session); waits for an idle board (up to 20 min);
# after the hold, if another process waits on the board lock, sleeps as long as the hold.
TAG=$1; shift
if [ -z "$K3LOCK_INNER" ]; then
  exec env K3LOCK_INNER=1 flock /scratch2/dima/mb_k3_ports/.board_queue "$0" "$TAG" "$@"
fi
L=/scratch2/dima/vsros_sweep/k3_synth/logs; mkdir -p $L
K3=root@10.0.3.2; D=/root/dima_k3_vsros_synth
ok=0
for i in $(seq 40); do
  ssh $SSHO $K3 "export PATH=/usr/local/bin:/usr/bin:/bin; flock /root/dima_k3.lock $D/idle.sh" > $L/$TAG.idle 2>&1 && { ok=1; break; }
  sleep 30
done
[ $ok = 1 ] || { echo "$TAG SKIPPED: board busy"; exit 3; }
t0=$(date +%s)
ssh $SSHO $K3 "export PATH=/usr/local/bin:/usr/bin:/bin; flock /root/dima_k3.lock bash -c 'cd $D && $D/idle.sh > logs/$TAG.idle_pre 2>&1; $*; rc=\$?; $D/idle.sh > logs/$TAG.idle_post 2>&1; cat logs/$TAG.idle_pre logs/$TAG.idle_post >&2; exit \$rc'" > $L/$TAG.log 2> $L/$TAG.idle_after
rc=$?
t1=$(date +%s); hold=$((t1-t0))
echo "$TAG rc=$rc hold_s=$hold"
echo "$TAG rc=$rc hold_s=$hold $(date +%FT%T)" >> $L/holds.txt
w=$(ssh $SSHO $K3 'pgrep -fc "^flock /root/dima_k3[.]lock"' 2>/dev/null)
q=$(pgrep -fa "flock /scratch2/dima/mb_k3_ports/[.]board_queue" | grep -v -- "$TAG" | grep -vc "pgrep")
if [ "${w:-0}" -gt 0 ] || [ "${q:-0}" -gt 0 ]; then echo "  others waiting (board $w, queue $q): sleeping ${hold}s"; sleep $hold; fi
exit $rc
