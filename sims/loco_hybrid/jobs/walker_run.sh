#!/bin/bash
# walker_run.sh TAG <isaac_hybrid.py args...>: one Isaac run with the loco mode tables on the K3 XPU-RT walker
# (--board walker, one env). Opens a walker session (board_k3/submit_walker.sh; it serves one connection), runs the
# runner against its socket, then plots the walker tables against the session's trace (tools/plot_walker_gantt.py).
# Result $OUT/res/TAG.json, log $OUT/logs/TAG.log, board trace $RD/out/TAG/serve.err, Gantt $GANTT_DIR/TAG_gantt.png (default $OUT/media/misc/walker/gantt).
# Env: hil_env.sh + rocky_env.sh (RD, K3_REMOTE, K3BIN = runtime/walker/build/xw_interp_k3, ARBITER).
TAG=$1; shift
J=$(cd $(dirname $0) && pwd); A=${ARBITER:-arbiter}
export WALKER_SOCK=${WALKER_SOCK:-/tmp/${USER}_k3walker.sock}
G=${GANTT_DIR:-$OUT/media/misc/walker/gantt}
mkdir -p $OUT/res $OUT/logs $G
[ -f $OUT/res/$TAG.json ] && { echo "skip $TAG"; exit 0; }
ID=$(bash $J/../board_k3/submit_walker.sh $TAG ${K3_SESSION_S:-3600} | grep -o "queued [0-9a-f]*" | cut -d' ' -f2)
echo "$(date -u +%T) walker session $ID for $TAG" >> $OUT/progress.log
until $A tail $ID 2>/dev/null | grep -q "SERVING on"; do $A tail $ID 2>/dev/null | grep -q "exit=" && { echo "session $ID ended early" >> $OUT/progress.log; exit 1; }; sleep 5; done
cd $RISKYBIRD_SIM
timeout ${JOB_TIMEOUT:-7200} $ISAAC_PY scripts/loco_hybrid/isaac_hybrid.py --headless --board walker --walker_sock $WALKER_SOCK "$@" --out $OUT/res/$TAG.json > $OUT/logs/$TAG.log 2>&1
rc=$?
until $A tail $ID 2>/dev/null | grep -q "SESSION ENDED\|exit="; do sleep 5; done
$A tail -n 1000000 $ID > $OUT/logs/${TAG}_session.log 2>&1
echo "$(date -u +%T) END $TAG rc=$rc $(grep -o '"res": .*' $OUT/logs/$TAG.log | tail -1 | cut -c1-300)" >> $OUT/progress.log
D=$RD/${WALKER_DIR:-wtabs/serve}
SL=(); P=$(grep -o " ft3/pk_[a-z0-9]*" $D/models.txt | head -1)
[ -n "$P" ] && SL=(--stu-label "student (ft_T3 ${P##*pk_}, 2 steps, live wire)")
${CTRL_PY:-python3} $J/../tools/plot_walker_gantt.py --tables $(ls $D/m?_*.table | tr '\n' , | sed 's/,$//') --trace $RD/out/$TAG/serve.err \
  --out $G/${TAG}_gantt.png --t0 ${GANTT_T0:-0} --win ${GANTT_WIN:-3} --title "XPU-RT walker mode tables on the K3, Isaac course ($TAG)" "${SL[@]}" | tee -a $OUT/progress.log
