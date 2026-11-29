#!/bin/bash
# A12/A12b/A13a/A14/A15/A17/A19/A20/A22 provenance, appended to PROVENANCE.txt
A=/scratch2/dima/vsros_sweep/a9_ventuno; O=$A/PROVENANCE.txt; R="ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q arduino@127.0.0.1"
{
echo; echo "==================== A12 paired session and follow-ups, written $(date -Is)"
echo "== ModelBlaster vsros-a9-ventuno"; git -C $A/modelblaster log --oneline -6
echo "== XPU-RT vsros-a9-ventuno"; git -C $A/xpurt log --oneline -4
echo "== htp trees per network"
echo "   sweep cells (A9 XPU-RT walker k3ir_a12, ROS ros_a9q): hexagon-v75 9a4e5c33 (read-only snapshot merged into vsros-a9-ventuno)"
echo "   legged_nav (A20/A22: walker k3ir_a20, ROS ros_a9q8): htp-vipl-w8a8 375a39e4 (worktree $A/mb_q8, detached, read only): q8 ViPlanner CAL-W S1 + DA-V2 / CLIPSeg exact default kernels of that tree (hexagon-v75 f2b291bd line)"
md5sum /scratch/dima/ventuno/vipl_w8a8/plans/vipl_q8_calw_S1.{plan,wblob,cblob} $A/mb_q8/harness_hexagon/build/libmbhtp_skel.so $A/modelblaster/harness_hexagon/build/libmbhtp_skel.so
echo "== board binaries"; $R 'cd /home/arduino/vq/vsros/a9; md5sum k3ir_a12/build/k3ir_vqa9 k3ir_a20/build/k3ir_vqa9 ros/ros_a9q ros/ros_a9q8 htp_q8/libmbhtp_skel.so htp/libmbhtp_skel.so /home/arduino/vq/vsros/a10/mb/harness_k3ir/build/k3ir_vq /home/arduino/vq/vsros/a7/rt/ros_rt_bin'
echo "== A9 walker config: HTP proxy hart 16 on CPU 2, CPU-fallback ops inline on it (measured best, profile/proxy); htp completion poll: unbounded spin on that dedicated core; solver cores B 0,1,3 (widths 1-3) / L 4-7 (1/2/4); one HTP lane (our htp: no concurrent sessions); SCHED_FIFO 20; warm-up table + measured table (1 epoch)"
echo "== A10 walker config (handed-over binary vsros-a10 91d4a832): HTP lanes per cell = max(2, A7 HTP nodes): 3net/control_mix/perception_heavy/saturation 2, depth_contended/tight_loop_hot 3, scale_ladder 6; proxies on CPUs 3,2,1,0,7,6; --qnn-poll-us 9999; concurrent periodic lane profiles a10x/prof/L*"
echo "== profiles: periodic form, profile/profile_a12.json (+ B4 on CPUs 0-3 for the A6 rule), solver tree gen_a12; A10 a10x/gen_L{2,3,6}"
echo "== builds: trained FastDepth 224 (ckpt_epoch12, SKIPS=1, A14 bank nyu_224.npz md5 9ef8899c...); mlp_control/_sd fp32 (A13a; byte-identical to a11_mlp/a13a/fp32/ventuno); mlp rungs on the A11 real-rollout bank"
md5sum $A/builds/fastdepth/nhwc.{plan,wblob} $A/builds/mlp_control/fp32.{plan,wblob} $A/builds/mlp_control_sd/fp32.{plan,wblob}
echo "== vendor builds: A15 recalibrated w8a8 contexts a15/<net>/ctx (32-sample A8 banks); trained FastDepth fp16 context a7fd/ctx/fastdepth_fp16.bin; selections results/a17_vendor_selection.csv (A17 bars)"
md5sum $A/a15/*/ctx/*_w8a8.bin $A/a7fd/ctx/fastdepth_fp16.bin
echo "== solves (A9 cells: solve/<cell>/solve.log; A10: a10x/cells/<cell>/solve.log)"
for d in $A/solve/*/ $A/a10x/cells/*/; do echo "$d $(grep -E 'cpsat status=|FALLBACK to the hint' $d/solve.log 2>/dev/null | tail -1 | cut -c1-60) $(grep -E 'window misses=' $d/solve.log 2>/dev/null | tail -1 | grep -o 'misses=[0-9]*')"; done
echo "== A22: legged_nav solved with XPURT_ARENA_LIMIT=HTP:2:viplanner,da2_depth,clipseg; CLIPSeg H and L profiles removed (A78C kinds only)"
echo "== superseded: results_a12_superseded_qairt_vipl/ (A12 legged_nav with the Q277 QAIRT ViPlanner unit: off-trail calibration failure, A20); results/cells_cpsat_{default,tuned}_ros.csv (A9 unpaired, one HTP lane, proxy on CPU 7: sensitivity)"
} >> $O 2>&1
echo appended
