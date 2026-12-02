#!/bin/bash
# ARBITER JOB (qcom), queued by submit.sh: run each optrace context three times with qnn-net-run and detailed optrace
# profiling, and fetch the profiling logs to $VQ_OPT/out.
set -uo pipefail
S="$ARBITER_SSH"; O=$VQ_OPT; D=$VQ_OPT_REMOTE
$S "rm -rf $D && mkdir -p $D"
( cd $O/stage && tar cf - . ) | $S "tar xf - -C $D && du -sh $D"
$S "source $VQ_REMOTE_ENV; for m in yolo vipl dlm da2 clip; do cd $D/\$m && timeout 300 qnn-net-run --backend libQnnHtp.so --retrieve_context \$m.bin --input_list input_list.txt --output_dir out --profiling_level detailed --profiling_option optrace --perf_profile burst > run.log 2>&1; echo \$m rc=\$?; done"
$S "cd $D && tar czf - */out/qnn-profiling-data*.log */run.log" > $O/optrace_out.tgz && mkdir -p $O/out && tar xzf $O/optrace_out.tgz -C $O/out && echo FETCHED
