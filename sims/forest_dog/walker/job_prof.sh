#!/bin/bash
# ARBITER JOB (qcom), queued by submit.sh prof: stage the kit to $VQ_WALKER_REMOTE, build the canonical walker on the
# board (QNN only: make ventuno ORT=0), run the four isolated profiling tables, fetch traces to $VQ_WALKER/out.
set -uo pipefail
S="$ARBITER_SSH"; D=$VQ_WALKER_REMOTE; O=$VQ_WALKER/out
$S "cat $VQ_REMOTE/ctx/MANIFEST && mkdir -p $D"
( cd $VQ_WALKER/stage && tar czf - . ) | $S "rm -rf $D/src $D/in $D/tabs && tar xzf - -C $D && du -sh $D"
$S "cd $D/src/XPU-RT/runtime/walker && make ventuno ORT=0 MB=$D/src/mb QNN_INC=$VQ_REMOTE_QNN_INC > $D/build.log 2>&1; echo build rc=\$?; grep -E 'error|undefined' $D/build.log | head; mkdir -p $D/bin $D/out && cp build/xw_interp_vq $D/bin/ && md5sum $D/bin/xw_interp_vq"
T=tabs/prof/prof_clipseg_H1.txt,tabs/prof/prof_da2_H1.txt,tabs/prof/prof_viplanner_H1.txt,tabs/prof/prof_yolo_H1.txt
$S "cd $D && rm -rf out/* && source $VQ_REMOTE_ENV && timeout 600 bin/xw_interp_vq mm --platform vq --models tabs/fd.models --tables $T --out out/prof --proxy-cpu 16:7 --fifo 20 --dump out/prof > out/prof.log 2>&1; echo prof rc=\$?; grep -E '^RESULT|QNNSEG|rror' out/prof.log"
mkdir -p $O && $S "cd $D && tar czf - out/prof.*" | tar xzf - -C $O && echo FETCHED
