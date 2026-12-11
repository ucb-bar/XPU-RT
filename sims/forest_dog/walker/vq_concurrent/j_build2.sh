#!/bin/bash
# ARBITER JOB (qcom, vq-concurrent): re-upload the walker + gpu_mpc sources, build libgmpc.a + gmpc_bench and the walker
# with the gmpc model form (GM=), keep the previous walker as bin/xw_interp_vqa9_nogm.
set -uo pipefail
S="$ARBITER_SSH"; W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_concurrent; D=/home/arduino/xpurt_vq_conc
$S "cd $D && rm -rf src/XPU-RT/runtime/walker gpu_mpc"
( cd $W/stage && tar czhf - src/XPU-RT/runtime/walker gpu_mpc ) | $S "cd $D && tar xzf -"
$S "cd $D/gpu_mpc && export OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd && make -s build/gmpc_bench build/libgmpc.a > $D/build_gmpc.log 2>&1; echo gmpc rc=\$?; grep -E ' error' $D/build_gmpc.log | head; cp build/gmpc_bench $D/bin/ && md5sum $D/bin/gmpc_bench
  cp -n $D/bin/xw_interp_vqa9 $D/bin/xw_interp_vqa9_nogm
  cd $D/src/XPU-RT/runtime/walker && rm -rf build && make ventuno_a9 MB=$D/src/mb HX=$D/htp AO=$D/src/mb/harness_adreno GM=$D/gpu_mpc QNN_INC=/home/arduino/vq/qairt-2.45/include/QNN > $D/build_walker.log 2>&1; echo walker rc=\$?; grep -E -B3 ' error|undefined|cannot find' $D/build_walker.log | head -20; cp build/xw_interp_vqa9 $D/bin/xw_interp_vqa9_gm && md5sum $D/bin/xw_interp_vqa9_gm"
