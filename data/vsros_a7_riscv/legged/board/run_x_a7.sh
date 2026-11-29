#!/bin/bash
# run_x_a7.sh FAM NAME : primary XPU-RT arm for A7 (unchanged: k3_synth k3ir mm walker k3ir_mm md5 58c39e3f on
# tabs/x_cpsat_FAM.txt = CP-SAT warm-best tables, --shed 0, SCHED_FIFO 20 via k3_rt_run.sh), in the A7 dir.
FAM=$1; N=$2; cd /root/dima_vsros_a7/legged/x
rm -f out/$N.*
/root/dima_k3_watch/k3_rt_run.sh 120 vsros_a7 -- ./k3ir_mm mm --models models.txt --tables tabs/x_cpsat_$FAM.txt \
  --out out/$N --shed 0 --fifo ${FIFO:-20} --dump out/$N > logs/$N.out 2>&1
rc=$?; echo "$N rc=$rc"; grep -E "^RESULT|WATCHDOG|rror|signal|refused|Killed" logs/$N.out | head -10; exit $rc
