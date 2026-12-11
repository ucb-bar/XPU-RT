#!/bin/bash
# serve_walker.sh (inside an arbiter k3 job, queued by submit_walker.sh): one loco-hybrid K3 session through the XPU-RT
# walker (k3-rocky). Stages the walker ($K3BIN as ./mb-interp) and the session files (paths relative to $RD, given as
# arguments: mode tables, models, serve spec, the gmpc open / request files, emap frames, student plan) to $K3_REMOTE,
# MANIFEST-gated as ModelBlaster notes/k3_rocky/scripts/k3job.sh, then relays ONE connection on $WALKER_SOCK to
# `mb-interp mm --tables $WALKER_TABLES --mode-epochs .. --serve-periodic $WALKER_SPEC --window-ms 20` (walker_remote.sh)
# for isaac_hybrid.py --board walker. No --fifo (no SCHED_FIFO outside k3_rt_run.sh). The walker's stderr (K3MMTRACE,
# MODEEP, RESULT) is kept on the board as out/$WALKER_TAG.err and fetched to $RD/out/$WALKER_TAG/ at the end.
set -e
H=$(cd "$(dirname "$0")" && pwd)
: ${ARBITER_SSH:?run inside an arbiter job} ${RD:?} ${K3_REMOTE:?} ${K3BIN:?} ${WALKER_SOCK:?} ${WALKER_TABLES:?} ${WALKER_TAG:?}
cd $RD
T=$(mktemp -d /tmp/k3walker.XXXX); : > $T/MANIFEST
ln -s $K3BIN $T/mb-interp; echo "mb-interp $(sha256sum $K3BIN | cut -c1-16)" >> $T/MANIFEST
for f in "$@"; do mkdir -p $T/$(dirname $f); ln -s $RD/$f $T/$f; echo "$f $(sha256sum $f | cut -c1-16)" >> $T/MANIFEST; done
if $ARBITER_SSH "cat $K3_REMOTE/MANIFEST 2>/dev/null" | cmp -s - $T/MANIFEST; then echo "board files up to date"; else
  (cd $T && tar chf - .) | $ARBITER_SSH "mkdir -p $K3_REMOTE && cd $K3_REMOTE && tar xf - && chmod +x mb-interp"; echo "staged"; fi
rm -rf $T
$ARBITER_SSH "nproc; cat /proc/loadavg; mkdir -p $K3_REMOTE/out; rm -f $K3_REMOTE/out/$WALKER_TAG.err"
rm -f $WALKER_SOCK
echo "SERVING on $WALKER_SOCK $(date -Is)"
socat UNIX-LISTEN:$WALKER_SOCK,mode=666 EXEC:$H/walker_remote.sh || true
rm -f $WALKER_SOCK
mkdir -p $RD/out/$WALKER_TAG
$ARBITER_SSH "cd $K3_REMOTE/out && cat $WALKER_TAG.err" > $RD/out/$WALKER_TAG/serve.err || true
grep -E '^(RESULT|WATCHDOG|MODEEP 0 )' $RD/out/$WALKER_TAG/serve.err | head; grep -ciE 'error|k3mm:' $RD/out/$WALKER_TAG/serve.err || true
echo "fetched to $RD/out/$WALKER_TAG; SESSION ENDED $(date -Is)"
