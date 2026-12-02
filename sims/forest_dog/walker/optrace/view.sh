#!/bin/bash
# view.sh: turn each fetched optrace log into a Chrome trace $VQ_OPT/trace_<m>.json (plus _runtrace.json) on the host.
# In the trace, tid 256 is the HMX unit and tids 512-515 the four HVX threads; times are in NPU cycles.
set -e
H=$(cd "$(dirname "$0")" && pwd); QD=$H/../../board/qd.sh
: ${VQ_OPT:?}
O=$VQ_OPT; export VQ_DATA=$O
declare -A G=([clip]=clip_fp32 [da2]=da2_fp32 [vipl]=vipl_ovr_w8a8h1_25mix [yolo]=yolo_fp32 [dlm]=dlm_fp32)
for m in yolo vipl dlm da2 clip; do
  $QD "qnn-profile-viewer --reader /qnn/lib/x86_64-linux-clang/libQnnHtpOptraceProfilingReader.so --input_log $O/out/$m/out/qnn-profiling-data_0.log --schematic $O/ctx_$m/${G[$m]}_schematic.bin --output $O/trace_$m.json" > $O/view_$m.log 2>&1
  echo "$m rc=$?"
done
