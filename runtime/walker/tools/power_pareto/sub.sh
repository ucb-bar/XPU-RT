#!/bin/bash
# garden: sub.sh TAG : SUBMIT the already written job $W/batch/TAG.sh to qcom (agent power-pareto, p2), wait for it, copy its
# log to $W/logs/TAG.log and unpack $W/xfer/TAG.tar into $W/xfer/TAG/; exit = job exit. env: VQ_TIMEOUT (s, default 600)
export PATH=/usr/bin:/bin
TAG=$1; W=/scratch2/dima/power_pareto; J=$W/batch/$TAG.sh; A=/scratch2/sam/arbiter/bin/arbiter; export ARBITER_AGENT=power-pareto; L=$W/logs
[ -f $J ] || { echo "sub: no $J"; exit 2; }
ID=$($A submit qcom --title "$TAG" -t ${VQ_TIMEOUT:-600} -p ${VQ_PRIO:-2} --json -f $J | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
[ -z "$ID" ] && { echo "$TAG submit failed"; exit 2; }
echo "$TAG submitted arbiter_job=$ID" >&2; echo "$ID" > $L/$TAG.id
while :; do $A wait $ID >/dev/null 2>&1; [ $? = 75 ] || break; done
OUT=$($A show $ID --json)
LOG=$(echo "$OUT" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("log",""))')
EX=$(echo "$OUT" | python3 -c 'import sys,json; d=json.load(sys.stdin); e=d.get("exit"); print(e if e is not None else 1)')
RS=$(echo "$OUT" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("reason",""))')
[ -f "$LOG" ] && cp "$LOG" $L/$TAG.log
[ -s $W/xfer/$TAG.tar ] && { mkdir -p $W/xfer/$TAG && tar -C $W/xfer/$TAG -xf $W/xfer/$TAG.tar; }
echo "$TAG rc=$EX reason=$RS arbiter_job=$ID"; exit $EX
