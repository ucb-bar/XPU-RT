#!/bin/bash
# run_x.sh FAM NAME : XPU-RT arm, the k3ir mm walker on tabs/x_FAM.txt (warm epoch + 1 measured epoch), --shed 0,
# SCHED_FIFO 20 through the guarded launcher (RLIMIT_RTTIME, hard timeout; walker rt_breath 50 ms), --dump outputs.
FAM=$1; N=$2
cd /root/dima_k3_vsros_synth
rm -f out/$N.*
/root/dima_k3_watch/k3_rt_run.sh 120 vsros_synth -- ./k3ir_mm mm --models models.txt --tables tabs/x_$FAM.txt \
  --out out/$N --shed 0 --fifo ${FIFO:-20} --dump out/$N > logs/$N.out 2>&1
rc=$?
echo "$N rc=$rc"
grep -E "^RESULT|WATCHDOG|rror|signal|refused|MMMODEL|CPU time|Killed" logs/$N.out | head -20
exit $rc
