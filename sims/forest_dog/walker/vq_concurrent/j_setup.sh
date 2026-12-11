#!/bin/bash
# ARBITER JOB (qcom, vq-concurrent): upload the stage (ModelBlaster sources from vq-dlm-resident, XPU-RT vq-concurrent
# runtime/walker + runtime/gpu_mpc, htp host sources, skels, the two light-percep DA-V2 plans), build the htp binary,
# libaocl, the walker (ventuno_a9) and gmpc_bench in /home/arduino/xpurt_vq_conc.
set -uo pipefail
S="$ARBITER_SSH"; W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_concurrent; D=/home/arduino/xpurt_vq_conc
$S "mkdir -p $D/out $D/bin && cd $D && rm -rf src htp htpbin skel_def skel_ut gpu_mpc"
( cd $W/stage && tar czhf - src htp htpbin skel_def skel_ut gpu_mpc plans ) | $S "cd $D && tar xzf - && md5sum skel_*/libmbhtp_skel.so plans/*/pk.plan"
$S "cd $D/htpbin && cp $D/htp/*.c $D/htp/*.h . && cp -r $D/htp/sdkinc . && bash board_build.sh > $D/build_htp.log 2>&1; grep -E -B3 ' error|undefined' $D/build_htp.log | head; cp htp $D/bin/ && md5sum $D/bin/htp
  cd $D/src/mb/harness_adreno && make build/libaocl.a > $D/build_aocl.log 2>&1; echo aocl rc=\$?
  cd $D/src/XPU-RT/runtime/walker && rm -rf build && make ventuno_a9 MB=$D/src/mb HX=$D/htp AO=$D/src/mb/harness_adreno QNN_INC=/home/arduino/vq/qairt-2.45/include/QNN > $D/build_walker.log 2>&1; echo walker rc=\$?; grep -E -B3 ' error|undefined|cannot find' $D/build_walker.log | head -20; cp build/xw_interp_vqa9 $D/bin/ && md5sum $D/bin/xw_interp_vqa9
  cd $D/gpu_mpc && export OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd && make -s build/gmpc_bench > $D/build_gmpc.log 2>&1; echo gmpc rc=\$?; grep -E ' error' $D/build_gmpc.log | head; cp build/gmpc_bench $D/bin/ && md5sum $D/bin/gmpc_bench; df -h /home | tail -1"
