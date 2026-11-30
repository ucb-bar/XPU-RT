#!/bin/bash
# ARBITER JOB (board k1): ONE run of one arm of one cell. Board only through $ARBITER_SSH; no board locks.
#   arb_job_run.sh <cell> <arm: cpsat|cpsatl|rosdef|rostuned> <block tag> <out_file>
# Checks per-core idleness first (exit 3 if busy > 20 %, the run is then repeated by the orchestrator); writes stdout
# on the board, gzips it and fetches it with retries (the K1 sshd drops big plain streams).
set -uo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin
VS=/scratch2/dima/vsros_sweep/k1; CELL=$1; ARM=$2; BT=$3; F=$4; B=$VS/bins/$CELL; S="$ARBITER_SSH"
SPEC=$VS/xpurt/data/toplevel/vsros_k1/networks_$CELL.json; PY=/scratch2/dima/k3_rt/venv/bin/python
ic=$($S 'a=$(grep "^cpu[0-9]" /proc/stat); sleep 2; b=$(grep "^cpu[0-9]" /proc/stat); paste <(echo "$a") <(echo "$b") | awk "{n=NF/2; t1=0;t2=0; for(i=2;i<=n;i++){t1+=\$i; t2+=\$(i+n)}; i1=\$5+\$6; i2=\$(5+n)+\$(6+n); busy=100*(1-(i2-i1)/(t2-t1)); printf \"%s=%.1f \", \$1, busy; if(busy>m)m=busy} END{printf \"MAXBUSY=%.1f\n\", m}"')
echo "$(date -Is) $CELL $ARM $BT idle: $ic" >> $VS/logs/idle_runs.log
mb=$(echo "$ic" | grep -oP 'MAXBUSY=\K[0-9.]+'); [ -n "$mb" ] && awk "BEGIN{exit !($mb < 20)}" || { echo "BUSY $ic"; exit 3; }
rl=/root/dima_vsros_k1/run_out_$ARBITER_JOB_ID.txt
case $ARM in
  cpsat)    $S "cd /root/dima_vsros_k1/xpurt && ulimit -n 8192 && XPURT_RT_PRIO=0 ./xpurtcp_$CELL > $rl 2>&1; echo rc=\$? >> $rl" ;;
  cpsatl)   $S "cd /root/dima_vsros_k1/xpurt && ulimit -n 8192 && XPURT_RT_PRIO=0 ./xpurtcpl_$CELL > $rl 2>&1; echo rc=\$? >> $rl" ;;
  rosdef)   N=$($PY $VS/scripts/ros_nets.py $SPEC --default); $S "cd /root/dima_vsros_k1/ros/$CELL && ./ros2_$CELL --nets=$N > $rl 2>&1; echo rc=\$? >> $rl" ;;
  rostuned) N=$(cat $B/tuned_nets.txt); $S "cd /root/dima_vsros_k1/rost/$CELL && ./ros2t_$CELL --nets=$N > $rl 2>&1; echo rc=\$? >> $rl" ;;
  *) echo "bad arm $ARM"; exit 2 ;;
esac
$S "gzip -f $rl"
ok=0
for t in 1 2 3 4 5; do
  $S "cat $rl.gz" > $F.gz 2>/dev/null && gzip -t $F.gz 2>/dev/null && { ok=1; break; }; sleep 10
done
if [ $ok = 1 ]; then gunzip -f $F.gz; $S "rm -f $rl.gz"; echo "RUN_FETCHED $F"; else echo "fetch failed" > $F; echo FETCH_FAILED; exit 4; fi
