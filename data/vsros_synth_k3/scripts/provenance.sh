#!/bin/bash
# provenance.sh > PROVENANCE.txt
source /scratch2/dima/vsros_sweep/k3_synth/scripts/sshopts.sh
K=/scratch2/dima/vsros_sweep/k3_synth; cd $K
echo "# vsros_sweep K3 synthetic families legged_nav / legged_vla: provenance ($(date -u +%FT%TZ))"
echo "## code (clean history)"
echo "ModelBlaster worktree $K/modelblaster branch vsros-synth HEAD $(git -C modelblaster rev-parse HEAD)"
echo "  parent k3-mm-kernopt f9c6dbf0 (k3-mm-runtime 2c832aae + k3-kernopt2 811ff176), descends from the clean pin 51e4f1bc: $(git -C modelblaster merge-base --is-ancestor 51e4f1bc HEAD && echo yes)"
echo "  tracked changes vs f9c6dbf0: $(git -C modelblaster diff --stat f9c6dbf0 HEAD | tail -1)"
echo "  uncommitted: $(git -C modelblaster status --short | grep -v '^??' | wc -l) files"
echo "XPU-RT worktree $K/XPU-RT branch vsros-synth HEAD $(git -C XPU-RT rev-parse HEAD)"
echo "  parent k3-mm-kernopt dc0215a (k3-mm-runtime e1b248f + CP-SAT hint fix 1a288e0/42d7780), descends from clean 4a86c2b: $(git -C XPU-RT merge-base --is-ancestor 4a86c2b HEAD && echo yes)"
echo "  uncommitted tracked: $(git -C XPU-RT status --short | grep -v '^??' | wc -l) files"
echo "Kernel pass: k3_mmkopt (/scratch2/dima/k3_mmkopt, k3-kernopt2 kernels in the multi-model walker), newer than k3_mmrt; its"
echo "  group profiles (work/gen_iso) and op groups (work/groups.json) used unchanged; model builds = /root/dima_k3_mmkopt/{clip,da2,dlm,svla,vipl} (symlinked)"
echo "Toolchain: SpacemiT v1.1.2 riscv64-unknown-linux-gnu (cross, k3ir objects); board g++ $(ssh $SSHO root@10.0.3.2 'g++ -dumpfullversion') (ROS 2 harness), ROS 2 Humble user-space prefix /root/dima_k3_ros2/ros/root, rmw_fastrtps_cpp"
echo "Solver: scripts/solve.sh (run_xpurt_schedule.py --solver auto --time-limit 120 --profiled --core-time-price auto, contract work/contract_k3ir_mm.json = k3_mmkopt copy, CP-SAT workers 4)"
echo "## md5"
md5sum modelblaster/harness_k3ir/src/k3ir.c modelblaster/harness_k3ir/build/k3ir_k3 modelblaster/harness_k3ir/build/lib/libk3ir.a \
  board/up/k3ir_mm board/up/libk3ir.a board/up/ros/ros2_synth.cpp board/up/models.txt board/up/cfg/*.ros board/up/tabs/x_*.txt \
  specs/*.json sched/legged_nav.json sched/legged_vla.json work/groups.json work/contract_k3ir_mm.json \
  /scratch2/dima/vsros_sweep/synthetic/families.json /scratch2/dima/vsros_sweep/k3_synth/results/placement.json
echo "board:"
ssh $SSHO root@10.0.3.2 'cd /root/dima_k3_vsros_synth && md5sum k3ir_mm libk3ir.a ros/ros2_synth ros/ros2_synth.o ros/ros2_synth.cpp && md5sum dlm/int8/pk.plan vipl/mixed_nhwc/pk.plan clip/mixed/pk.plan da2/mixed/pk.plan svla/mixall/vision.plan svla/mixall/prefix.plan svla/mixall/step.plan; uname -r'
echo "profiles (gen_iso results.csv, concatenated md5): $(cat $(find /scratch2/dima/k3_mmkopt/work/gen_iso/profile -name results.csv | sort) | md5sum | cut -d' ' -f1)"
