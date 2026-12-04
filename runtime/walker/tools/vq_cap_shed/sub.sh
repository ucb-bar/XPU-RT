#!/bin/bash
# host: sub.sh TAG : SUBMIT the already written job $W/batch/TAG.sh to qcom (agent xpurt-cap-shed, p2), wait, copy its
# log to $W/logs/TAG.log; exit = job exit. env: VQ_TIMEOUT (s, default 600)
export PATH=/usr/bin:/bin
TAG=$1; W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/xpurt_cap_shed_board; J=$W/batch/$TAG.sh; A=${ARBITER:-arbiter}; export ARBITER_AGENT=xpurt-cap-shed; L=$W/logs
[ -f $J ] || { echo "sub: no $J"; exit 2; }
ID=$($A submit qcom --title "$TAG" -t ${VQ_TIMEOUT:-600} -p 2 --json -f $J | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
[ -z "$ID" ] && { echo "$TAG submit failed"; exit 2; }
echo "$TAG submitted arbiter_job=$ID" >&2; echo "$ID" > $L/$TAG.id
while :; do $A wait $ID >/dev/null 2>&1; [ $? = 75 ] || break; done
OUT=$($A show $ID --json)
LOG=$(echo "$OUT" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("log",""))')
EX=$(echo "$OUT" | python3 -c 'import sys,json; d=json.load(sys.stdin); e=d.get("exit"); print(e if e is not None else 1)')
RS=$(echo "$OUT" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("reason",""))')
[ -f "$LOG" ] && cp "$LOG" $L/$TAG.log
echo "$TAG rc=$EX reason=$RS arbiter_job=$ID"; exit $EX
