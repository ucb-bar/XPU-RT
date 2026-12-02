#!/bin/bash
# garden: bil_scored.sh CFG KW CELL "GMPC_P" : one scored board-in-the-loop session = one cell x seeds 0,1 (one arbiter job)
#   CFG m2 (N512 H25 D2, 50 Hz, latency 0) | m3v3 (N512 H25 D4, replan 2, latency 1); KW keep-warm ms (0 = off)
W=/scratch2/dima/vq_integ; CFG=$1; KW=$2; CELL=$3; GP=$4; TAG=${CFG}_kw${KW}_${CELL/:/_}
if [ $CFG = m2 ]; then A="--N 512 --H 25 --hn 5 --nd 2"; else A="--N 512 --H 25 --hn 5 --nd 4 --replan 2 --latency 1"; fi
ID=$($W/scripts/bil_submit.sh $TAG $CFG $CFG@G $KW "$GP")
echo "$TAG arbiter_job=$ID"
until /scratch2/sam/arbiter/bin/arbiter tail $ID 2>/dev/null | grep -q SERVING; do
  st=$(/scratch2/sam/arbiter/bin/arbiter show $ID --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["state"])'); [ "$st" = done ] && { echo "$TAG session ended before serving"; exit 1; }; sleep 5; done
/scratch2/dima/loco_hybrid/ctrl/venv/bin/python $W/code/bil_run.py --planner board --cells $CELL --seeds 0,1 $A --out $W/results/bil/$TAG.json > $W/logs/bil_$TAG.client 2>&1
echo "$TAG client rc=$?"; grep -E '^\{' $W/logs/bil_$TAG.client
