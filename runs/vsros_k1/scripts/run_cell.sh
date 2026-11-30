#!/bin/bash
# 5 blocks x (one XPU-RT run + one ROS 2 run) of one built cell, arm order alternating between
# blocks (odd blocks XPU-RT first). Strictly serial, SCHED_OTHER, no system change.
# A run lost to infrastructure (no trace / ssh failure / busy board) is repeated once at the end.
set -uo pipefail
source /scratch2/dima/vsros_sweep/k1/env.sh
FAM=$1; CFG=$2; CELL=${PFX:-k1v}_${FAM}_${CFG}; NB=${NB:-5}
SPEC=$XPURT_ROOT/data/toplevel/vsros_k1/networks_$CELL.json
# ARMS="xpurt ros" (default, the declared arm) or ARMS="cpsat ros" (PREDECLARE A2: XPU-RT (CP-SAT) + fresh ROS 2)
ARMS=${ARMS:-xpurt ros}
B=$VS/bins/$CELL
case "$ARMS" in
  "cpsat ros")    O=$VS/runs_cpsat/$CELL; RJ=$VS/results/runs_cpsat.jsonl ;;
  "cpsat rosdef") O=$VS/runs_cpsat_defros/$CELL; RJ=$VS/results/runs_cpsat_defros.jsonl ;;  # A5
  "cpsat rostuned") O=$VS/runs_cpsat_tunedros/$CELL; RJ=$VS/results/runs_cpsat_tunedros.jsonl ;;  # A6
  *)              O=$VS/runs/$CELL; RJ=$VS/results/runs.jsonl ;;
esac
mkdir -p $O
XB=/root/dima_vsros_k1/xpurt; RB=/root/dima_vsros_k1/ros/$CELL
XBIN=xpurt_$CELL; [ "${ARMS%% *}" = cpsat ] && XBIN=xpurtcp_$CELL
RMD=$B/ros_md5.txt; [ "${ARMS##* }" = rostuned ] && RMD=$B/rost_md5.txt
[ -x $B/$XBIN ] && [ -s $RMD ] || { echo "$CELL NOT_BUILT"; exit 1; }
if [ "${ARMS##* }" = rostuned ]; then NETS=$(cat $B/tuned_nets.txt); RB=/root/dima_vsros_k1/rost/$CELL; RBIN=ros2t_$CELL
else NETS=$($PY $VS/scripts/ros_nets.py $SPEC $([ "${ARMS##* }" = rosdef ] && echo --default)); RBIN=ros2_$CELL; fi
echo "$NETS" > $O/ros_nets.txt
timeout 120 ssh k1 "mkdir -p $XB" </dev/null && timeout 300 scp -q $B/$XBIN k1:$XB/ </dev/null || { echo "$CELL SCP_FAIL"; exit 1; }
wait_idle() {
  for i in $(seq 1 120); do
    ic=$($VS/scripts/idle_check.sh); mb=$(echo "$ic" | grep -oP 'MAXBUSY=\K[0-9.]+')
    echo "$(date -Is) $CELL idle: $ic" >> $VS/logs/idle_runs.log
    [ -n "$mb" ] && awk "BEGIN{exit !($mb < 20)}" && return 0
    sleep 30
  done; return 1
}
one() {  # arm block tag
  local arm=$1 b=$2 f=$O/${1}_b$2.txt
  # stdout is written ON THE BOARD and copied back: streaming a large trace through ssh kills the
  # K1's sshd (documented in run_xpurt_k1.sh; seen here on bimodal, 4536 instances).
  local rl=/root/dima_vsros_k1/run_out.txt
  if [ $arm = xpurt ] || [ $arm = cpsat ]; then
    timeout 1800 ssh k1 "cd $XB && ulimit -n 8192 && ./$XBIN > $rl 2>&1; echo rc=\$? >> $rl" </dev/null
  else
    timeout 1800 ssh k1 "cd $RB && ./$RBIN --nets=$NETS > $rl 2>&1; echo rc=\$? >> $rl" </dev/null
  fi
  # gzip on the board (a multi-MB plain trace makes the K1's sshd drop scp too), retry the fetch,
  # and delete the board copy only after a good fetch.
  timeout 300 ssh k1 "gzip -f $rl" </dev/null
  local ok=0
  for t in 1 2 3 4 5; do
    if timeout 600 scp -q k1:$rl.gz $f.gz </dev/null && gzip -t $f.gz 2>/dev/null; then ok=1; break; fi
    sleep 10
  done
  if [ $ok = 1 ]; then gunzip -f $f.gz; timeout 60 ssh k1 "rm -f $rl.gz" </dev/null; else echo "fetch failed" > $f; fi
  local j; j=$($PY $VS/scripts/parse_run.py $SPEC $arm $f $b $CELL)
  echo "$j" >> $RJ
  echo "  $CELL b$b $arm $(echo "$j" | $PY -c 'import json,sys;d=json.load(sys.stdin);print("A=%.3f ms"%d["A_ms"] if d["ok"] else "FAIL "+d.get("why",""), d.get("misses",""), d.get("max_abs_err",""))')"
  echo "$j" | grep -q '"ok": true'
}
RETRY=()
for b in $(seq 1 $NB); do
  wait_idle || { echo "$CELL board busy, stopping"; exit 2; }
  set -- $ARMS; if [ $((b % 2)) = 1 ]; then order="$1 $2"; else order="$2 $1"; fi
  for arm in $order; do one $arm $b || RETRY+=("$arm:$b"); done
done
for r in "${RETRY[@]:-}"; do
  [ -z "$r" ] && continue
  wait_idle; one ${r%%:*} ${r##*:}r || true
done
timeout 120 ssh k1 "rm -f $XB/$XBIN; rm -rf $RB" </dev/null
echo "$CELL RUN_DONE"
