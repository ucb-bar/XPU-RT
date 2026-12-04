#!/bin/bash
# garden: bil_one.sh TAG : SUBMIT the already written session job batch/bil_TAG.sh (qcom, vq-integ2, p2), wait until it serves,
# run the client (args batch/bil_TAG.args) -> results/bil/TAG.json, then wait for the job's end (log + trace fetched).
W=/scratch2/dima/vq_integ2; T=$1; A=/scratch2/sam/arbiter/bin/arbiter; export ARBITER_AGENT=vq-integ2
J=$W/batch/bil_$T.sh; [ -f $J ] || { echo "no $J"; exit 2; }
ID=$($A submit qcom -t ${BIL_TIMEOUT:-3600} -p 2 --title bil_$T --json -f $J | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
echo "$T arbiter_job=$ID $(date -Is)"
until $A tail $ID 2>/dev/null | grep -q SERVING; do
  st=$($A show $ID --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["state"])'); [ "$st" = done ] && { echo "$T session ended before serving"; $A tail $ID | tail -5; exit 1; }; sleep 5; done
sleep 2
/scratch2/dima/loco_hybrid/ctrl/venv/bin/python $W/XPU-RT/runtime/gpu_mpc/bil/bil_run.py --sock $W/sock/$T.sock $(cat $W/batch/bil_$T.args) --out $W/results/bil/$T.json > $W/logs/bil_$T.client 2>&1
echo "$T client rc=$? $(date -Is)"; grep -E '^\{' $W/logs/bil_$T.client
while :; do $A wait $ID >/dev/null 2>&1; [ $? = 75 ] || break; done
L=$($A show $ID --json | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("log","")); print(d.get("reason",""), d.get("exit"), file=sys.stderr)') ; [ -f "$L" ] && cp "$L" $W/logs/bil_$T.log
echo "$T job done"; grep -E 'GMPCSTAT|GMPCSERVE|^RESULT|rror' $W/logs/bil_$T.log | head -5
