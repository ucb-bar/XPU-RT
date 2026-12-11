#!/bin/bash
# stage.sh: board build tree in ${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_integ/stage (vq-integ):
#  src/mb/interp       = vq-neon16's interp-layout plan interpreter (vq-concurrent's staged tree + the --neon-h16 port)
#  src/mb/runtime      = vq-concurrent's staged runtime
#  src/mb/harness_adreno = vq-gpu-yolo's staged harness_adreno (fused CNN path, AOCL_CNN)
#  src/mb/harness_gpu16  = ModelBlaster vq-integ harness_gpu16 (vq-gpu-f16 dlm16)
#  htp, htpbin, skel_def = vq-concurrent's (vq-dlm-resident htp host + hoisting, skel 2740ed4f)
#  src/XPU-RT/runtime/{walker,gpu_mpc,emap,speech} = XPU-RT vq-integ working tree
XR=${XPURT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}   # XPU-RT checkout (default: this one)
set -e
W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_integ; S=$W/stage; C=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_concurrent/stage
rm -rf $S; mkdir -p $S/src/mb $S/src/XPU-RT/runtime
cp -r ${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_neon16/walker/src/mb/interp $S/src/mb/interp; rm -f $S/src/mb/interp/backends/neon/*.orig
cp -r $C/src/mb/runtime $S/src/mb/runtime
cp -r ${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_gpu_yolo/stage/w/src/mb/harness_adreno $S/src/mb/harness_adreno
cp -r $W/mb/harness_gpu16 $S/src/mb/harness_gpu16
cp -r $C/htp $C/htpbin $C/skel_def $S/
for d in walker gpu_mpc emap speech; do cp -r $XR/runtime/$d $S/src/XPU-RT/runtime/$d; done
make -s -C $S/src/XPU-RT/runtime/gpu_mpc src/gmpc_gen.h   # generated model blocks: the board build needs no C++ compiler
rm -rf $S/src/XPU-RT/runtime/*/build $S/src/mb/*/build
( cd $XR && git rev-parse HEAD > $S/XPURT_HEAD && git status --short runtime > $S/XPURT_DIRTY )
chmod -R a+rX $S
du -sh $S
