#!/bin/bash
# garden: block until no vq-integ2 job is running or queued on qcom (arbiter wait on each, <= 9 min per call)
A=/scratch2/sam/arbiter/bin/arbiter; end=$(( $(date +%s) + ${1:-540} ))
while [ $(date +%s) -lt $end ]; do
  id=$($A status qcom --json | python3 -c 'import sys,json; d=json.load(sys.stdin)[0]; r=[j for j in (d.get("running") or []) + (d.get("queue") or d.get("queued") or []) if j.get("agent") in ("vq-integ2","vq_integ2")]; print(r[0]["id"] if r else "")')
  [ -z "$id" ] && { sleep 3; id=$($A status qcom --json | python3 -c 'import sys,json; d=json.load(sys.stdin)[0]; r=[j for j in (d.get("running") or []) + (d.get("queue") or d.get("queued") or []) if j.get("agent") in ("vq-integ2","vq_integ2")]; print(r[0]["id"] if r else "")'); [ -z "$id" ] && exit 0; }
  $A wait $id >/dev/null 2>&1
done
exit 75
