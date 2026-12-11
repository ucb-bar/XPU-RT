#!/bin/bash
# host: arbx.sh TAG CMD ARGS... : submit one qcom job (agent vq-concurrent), wait, copy its log to $W/logs/TAG.log; exit = job exit.
# env: VQ_TIMEOUT (s, default 600), VQ_PRIO (default 2)
export PATH=/usr/bin:/bin
TAG=$1; shift; A=${ARBITER:-arbiter}; export ARBITER_AGENT=vq-concurrent; L=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_concurrent/logs
ID=$($A submit qcom --title "$TAG" -t ${VQ_TIMEOUT:-600} -p ${VQ_PRIO:-2} --json -- "$@" | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
[ -z "$ID" ] && { echo "$TAG submit failed"; exit 2; }
echo "$TAG submitted arbiter_job=$ID" >&2
while :; do $A wait $ID >/dev/null 2>&1; [ $? = 75 ] || break; done
OUT=$($A show $ID --json)
LOG=$(echo "$OUT" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("log",""))')
EX=$(echo "$OUT" | python3 -c 'import sys,json; d=json.load(sys.stdin); e=d.get("exit"); print(e if e is not None else 1)')
RS=$(echo "$OUT" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("reason",""))')
[ -f "$LOG" ] && cp "$LOG" $L/$TAG.log
echo "$TAG rc=$EX reason=$RS arbiter_job=$ID"; exit $EX
