#!/bin/bash
# A16 K1 session: 5 blocks x {static XPU-RT lanes off (cpsat), static lanes on (cpsatl, cells with mlp nets only),
# default ROS 2 (rosdef), tuned ROS 2 (rostuned)}, arm order rotated by one per block. Strictly serial, SCHED_OTHER:
# the static walker runs with XPURT_RT_PRIO=0 (K1 rule; lanes = own single-hart worker thread, no RT priority).
# Needs: bins/<cell>/xpurtcp_<cell> [+ xpurtcpl_], ros_md5.txt (default/pinned ROS linked on the board under
# /root/dima_vsros_k1/ros/<cell>), rost_md5.txt (tuned ROS under rost/<cell>), tuned_nets.txt.
# Caller holds the K1 board lock. Run lost to infrastructure -> repeated once at the end.
#   run_session.sh <family> <config>       (PFX selects the cell prefix)
set -uo pipefail
source /scratch2/dima/vsros_sweep/k1/env.sh
FAM=$1; CFG=$2; CELL=${PFX:-k1v}_${FAM}_${CFG}; NB=${NB:-5}
SPEC=$XPURT_ROOT/data/toplevel/vsros_k1/networks_$CELL.json
B=$VS/bins/$CELL; O=$VS/runs_static/$CELL; RJ=$VS/results/runs_static.jsonl; mkdir -p $O
XB=/root/dima_vsros_k1/xpurt
ARMS="cpsat rosdef rostuned"; [ -x $B/xpurtcpl_$CELL ] && ARMS="cpsat cpsatl rosdef rostuned"
for f in xpurtcp_$CELL ros_md5.txt rost_md5.txt tuned_nets.txt; do [ -s $B/$f ] || { echo "$CELL NOT_BUILT ($f)"; exit 1; }; done
NDEF=$($PY $VS/scripts/ros_nets.py $SPEC --default); NTUN=$(cat $B/tuned_nets.txt)
echo "default: $NDEF" > $O/ros_nets.txt; echo "tuned: $NTUN" >> $O/ros_nets.txt; echo "arms: $ARMS" >> $O/ros_nets.txt
timeout 120 ssh k1 "mkdir -p $XB" </dev/null || { echo "$CELL SSH_FAIL"; exit 1; }
for x in xpurtcp_$CELL xpurtcpl_$CELL; do [ -x $B/$x ] && { timeout 300 scp -q $B/$x k1:$XB/ </dev/null || { echo "$CELL SCP_FAIL"; exit 1; }; }; done
wait_idle() {
  for i in $(seq 1 120); do
    ic=$($VS/scripts/idle_check.sh); mb=$(echo "$ic" | grep -oP 'MAXBUSY=\K[0-9.]+')
    echo "$(date -Is) $CELL idle: $ic" >> $VS/logs/idle_runs.log
    [ -n "$mb" ] && awk "BEGIN{exit !($mb < 20)}" && return 0
    sleep 30
  done; return 1
}
one() {  # arm block
  local arm=$1 b=$2 f=$O/${1}_b$2.txt rl=/root/dima_vsros_k1/run_out.txt
  case $arm in
    cpsat)    timeout 1800 ssh k1 "cd $XB && ulimit -n 8192 && XPURT_RT_PRIO=0 ./xpurtcp_$CELL > $rl 2>&1; echo rc=\$? >> $rl" </dev/null ;;
    cpsatl)   timeout 1800 ssh k1 "cd $XB && ulimit -n 8192 && XPURT_RT_PRIO=0 ./xpurtcpl_$CELL > $rl 2>&1; echo rc=\$? >> $rl" </dev/null ;;
    rosdef)   timeout 1800 ssh k1 "cd /root/dima_vsros_k1/ros/$CELL && ./ros2_$CELL --nets=$NDEF > $rl 2>&1; echo rc=\$? >> $rl" </dev/null ;;
    rostuned) timeout 1800 ssh k1 "cd /root/dima_vsros_k1/rost/$CELL && ./ros2t_$CELL --nets=$NTUN > $rl 2>&1; echo rc=\$? >> $rl" </dev/null ;;
  esac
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
read -ra AA <<< "$ARMS"; NA=${#AA[@]}
RETRY=()
for b in $(seq 1 $NB); do
  wait_idle || { echo "$CELL board busy, stopping"; exit 2; }
  for k in $(seq 0 $((NA - 1))); do arm=${AA[$(( (k + b - 1) % NA ))]}; one $arm $b || RETRY+=("$arm:$b"); done
done
for r in "${RETRY[@]:-}"; do [ -z "$r" ] && continue; wait_idle; one ${r%%:*} ${r##*:}r || true; done
timeout 120 ssh k1 "rm -f $XB/xpurtcp_$CELL $XB/xpurtcpl_$CELL; rm -rf /root/dima_vsros_k1/ros/$CELL /root/dima_vsros_k1/rost/$CELL" </dev/null
echo "$CELL SESSION_DONE"
