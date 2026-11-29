#!/bin/bash
# A9 VENTUNO provenance: commits, tracked changes, md5 of every binary / plan / spec / table, board build md5s.
A=/scratch2/dima/vsros_sweep/a9_ventuno; O=$A/PROVENANCE.txt
{
echo "vsros_sweep VENTUNO Q A9 (our best stack) provenance, written $(date -Is)"
echo "== ModelBlaster $A/modelblaster (branch vsros-a9-ventuno; local, not pushed)"
git -C $A/modelblaster log --oneline -8; git -C $A/modelblaster status --short | grep -v '^??' | head
echo "   base: ventuno-xpurt 7d6cb6b5 (k3-kernopt7 + neon-a78 merge 3c8968fe); merged read-only snapshots: hexagon-v75 9a4e5c33 (NPU agent's branch head at the port's start), adreno-ocl 5149c82d"
echo "== XPU-RT $A/xpurt (branch vsros-a9-ventuno; local)"
git -C $A/xpurt log --oneline -5
echo "   base: ventuno-xpurt 33f90c0 (descends from clean 4a86c2b); cherry-picks of vsros-k3 00de2e8 -> c12b8e9, 4523270 -> b3aef34, 1f659a1 -> 97e6280; 5887f9e was empty here (the same transfer-time fix is already in 33f90c0's cpsat_scheduler._integerize)"
echo "== solve env: XPURT_CPSAT_WARM=best XPURT_CPSAT_FALLBACK=hint XPURT_CPSAT_WORKERS=4 XPURT_CPSAT_PYTHON=/scratch2/dima/k3_rt/venv/bin/python --solver cpsat --cpsat-time-limit 120 --profiled --core-time-price auto, flock /scratch2/dima/vsros_sweep/.solve_lock; walker plumbing as ventuno-xpurt: XPURT_CODEGEN_CONTRACT=data/k3_mmkopt/contract_k3ir_mm.json (op k3ir_group), XPURT_UNSUPPORTED_PENALTY_MS=100000, OMP_NUM_THREADS=1"
echo "== toolchains: garden aarch64-linux-gnu-gcc-10 + clang 18 (k3ir_arm static), hexagon-clang 19.0.04 (SDK 6.4.0.2, DSP skel), board gcc 13 (htp host, aocl, k3ir_vqa9 walker), ros:jazzy-ros-base container gcc/g++ (ros_a9)"
echo "== scripts"; md5sum $A/scripts/*.py $A/scripts/*.sh $A/board/*.sh $A/ros/*.sh $A/ros/ros_a9.cpp
echo "== plans (pack_ir of builds/<net>/nhwc: int8_mixed conv_as_linear + f16 mixed + nhwc)"; md5sum $A/builds/*/nhwc.plan $A/builds/*/nhwc.wblob
echo "== garden binaries"; md5sum $A/modelblaster/harness_k3ir/build/k3ir_arm $A/modelblaster/harness_hexagon/build/libmbhtp_skel.so
echo "== board binaries"; ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q arduino@127.0.0.1 'cd /home/arduino/vq/vsros/a9; md5sum bin/k3ir_arm htp/htp htp/libmbhtp_skel.so aocl/harness_adreno/build/aocl k3ir/build/k3ir_vqa9 ros/ros_a9'
echo "== specs / tables / schedules"; md5sum $A/specs/*.json $A/walker/*.table $A/solve/*/sched.json 2>/dev/null
echo "== CP-SAT solve status per cell"; for d in $A/solve/*/; do f=$(basename $d); echo "$f: $(grep -E 'cpsat status=|FALLBACK to the hint' $d/solve.log | tail -1 | cut -c1-120)"; done
echo "== ROS 2 image"; ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q arduino@127.0.0.1 'docker image ls ros:jazzy-ros-base'
echo "== observed ROS 2 executor-thread affinity (A5 default / A6 tuned), first run of each arm per cell"
for d in $A/results/*/; do for a in default_rosd tuned_rost; do f=$d/${a}_r1.stdout; [ -f $f ] && { echo "-- $(basename $d) $a"; grep -E "AFFINITY|PROCESS|container_shell" $f; }; done; done
} > $O 2>&1
echo wrote $O
{
echo "== Q277 (Dima): ViPlanner in the legged_nav own-stack arms = 'ViPlanner: QAIRT W8A8 vendor-kernel unit': context /scratch/dima/ventuno/models/vipl_mul/ctx/vipl_mul_w8a8h1.25mix.bin (graph vipl_mul_ovr_w8a8h1_25mix, REPORT section 3 vipl_mul w8a8h1.25mix), copied to the board as /home/arduino/vq/vsros/a9/models/viplanner/vipl_mul_w8a8h1.25mix.bin"
md5sum /scratch/dima/ventuno/models/vipl_mul/ctx/vipl_mul_w8a8h1.25mix.bin
ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q arduino@127.0.0.1 'md5sum /home/arduino/vq/vsros/a9/models/viplanner/vipl_mul_w8a8h1.25mix.bin /home/arduino/vq/vsros/a9/models/viplanner/qnn_*.raw /home/arduino/vq/vsros/a9/models/{loco,viplanner,da2_depth,clipseg}/pk.plan /home/arduino/vq/vsros/a9/k3ir_q/build/k3ir_vqa9 /home/arduino/vq/vsros/a9/ros/ros_a9q; cat /home/arduino/vq/vsros/a9/ros/MD5_ros_a9q 2>/dev/null'
echo "   legged_nav runs use the QNN-capable builds: walker k3ir_q/build/k3ir_vqa9 (MB 51ed46e1 sources), ROS ros_a9q; the 7 sweep cells use k3ir/build/k3ir_vqa9 (MB 97a0cf41 sources) and ros_a9 (MD5 below)"
ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q arduino@127.0.0.1 'cat /home/arduino/vq/vsros/a9/ros/MD5_bin 2>/dev/null'
echo "== A8 calibration / held-out sets: /scratch2/dima/vsros_sweep/a8_recal/inputs (md5sum -c MD5SUMS: all OK at build time; files dated 11:16, builds 11:2x)"
} >> $O 2>&1
