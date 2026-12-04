#!/bin/bash
# garden: wait up to 170 s on the running vq-integ2 qcom job (arbiter wait), then print the campaign progress line
A=/scratch2/sam/arbiter/bin/arbiter
id=$($A status qcom --json | python3 -c 'import sys,json; d=json.load(sys.stdin)[0]; r=[j for j in (d.get("running") or []) + (d.get("queue") or []) if j.get("agent") in ("vq-integ2","vq_integ2")]; print(r[0]["id"] if r else "")')
[ -n "$id" ] && timeout 170 $A wait $id > /dev/null 2>&1
echo "$(ls /scratch2/dima/vq_integ2/results/bil/*_kw*.json 2>/dev/null | wc -l)/21 done; $(grep -vE '^\{' /scratch2/dima/vq_integ2/logs/bil_all.log | tail -1)"
