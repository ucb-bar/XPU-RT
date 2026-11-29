# vsros sweep, VENTUNO Q, PREDECLARE A9: our arms on our best stack (PRELIMINARY, not reviewed)

**The unpaired A9 ratios in the first part are superseded by the A12 paired session at the end of this file (they stay as the "one HTP lane, proxy on CPU 7" sensitivity).**

Written 2026-11-29 (A9 agent). Work dir /scratch2/dima/vsros_sweep/a9_ventuno. Results are preliminary until Dima
reviews them; nothing here is in the thesis. The A7 vendor arm is not rerun (as run, old pairing).

## What changed against the sweep's VENTUNO arms
- Kernels: every sweep network is a k3ir mixed int8 plan (int8_mixed with conv_as_linear: every ungrouped conv an
  im2col + int8 GEMM, dynamic per-row int8 activations, per-channel int8 weights; binary16 storage elsewhere; NHWC
  activations), run by our three backends: NEON k3ir kernels (A78C / A55), the htp kind on the v75 NPU
  (hexagon-v75 9a4e5c33, exact default kernels, read-only snapshot), aocl on the Adreno 623 (adreno-ocl 5149c82d).
  The old arms ran portable scalar codegen kernels on the CPU only.
- Lowering added for the k3ir runtime kinds (scripts/a9_build.py): conv2d_dw -> conv2d_grouped, elu / relu6 ->
  ewise1, conv + BN folded (f16_ir.lower_cnn), a BN that does not follow a conv (DroNet pre-activation) -> two ewise2
  ops (x * scale + shift, broadcast constants).
- Calibration: the A8 32-sample banks (/scratch2/dima/vsros_sweep/a8_recal/inputs, MD5SUMS OK). With dynamic per-row
  activations and alpha 0 they only set the fp16 islands (none triggered); accuracy is measured on the 8 A8 held-out
  inputs per backend output on the board.
- XPU-RT: the k3ir mm walker (ModelBlaster vsros-a9-ventuno) with kinds B (A78C 0-3, widths 1/2/4), L (A55 4-6,
  widths 1/2), H (the NPU, ONE lane, hart 16; its proxy thread and the htp CPU-fallback ops on CPU 7, which is
  therefore not offered to the solver), one dispatch per network job. New walker model forms hrun (htp) / grun
  (aocl): an entry's op units are issued as one device range (htp_enqueue_ops + htp_finish), so the lane is cut at
  op boundaries. Profiles: the walker itself, 25 back-to-back jobs, first 5 warm (solver inputs, not results).
  Solve: CP-SAT warm-best exactly as declared (A3/A3a/A4, 120 s, 4 workers, hint fallback, solve lock), XPU-RT
  vsros-a9-ventuno = ventuno-xpurt 33f90c0 + the vsros hint commits (5887f9e was already in the tree). Every cell:
  OPTIMAL. Walker under SCHED_FIFO 20, 2 epochs (epoch 0 warm, epoch 1 measured).
- Tuned ROS 2 (A6): one rclcpp node + SingleThreadedExecutor per network (one process, ros:jazzy-ros-base), each
  network on its fastest backend from the selection table; CPU backends by the A6 rule over (A78C, A55) x (1, 2, 4)
  on the walker profiles (k3ir team on the node's cores, master = the executor thread); NPU nodes unpinned, the NPU
  as one shared device (process mutex). Default ROS 2 (A5): every node neon k3ir, one unpinned worker (the library
  default). Same release semantics as the sweep's harness (instance 0 inline at t0, wall timer, warm-up inference).
  Harness ros/ros_a9.cpp; outputs checked byte-identical to the standalone backend (smoke runs).
- legged_nav (S2), newly runnable with the NPU lane: loco (DiffuseLoco student, ddpm) on neon, ViPlanner as the
  **"ViPlanner: QAIRT W8A8 vendor-kernel unit"** (Q277: vipl_mul_w8a8h1.25mix.bin, md5
  f377e4b8cc9f01aef9c0afce06f058e0) on the HTP lane, DA-V2 and CLIPSeg on our htp (lane shared with the QNN context,
  init share bit), K3 mixed plans. legged_vla not run (SmolVLA chunk has no htp walker form yet).

### Selection table (isolated latency, median of 20 after 5 warm-ups; rel-L2 vs fp32 on the 8 held-out A8 inputs)

| network | selected | neon best (cfg) ms | htp ms | aocl ms | rel-L2 neon / htp / aocl | MB int8 codegen rel-L2 (A8) | threshold | htp CPU-fallback ops | byte check |
|---|---|---|---|---|---|---|---|---|---|
| dronet | **b4** | 0.729 (b4) | 2.157 | 6.926 | 0.0250 / 0.0250 / 0.0250 | 0.0489 (A8 new) | 0.0978 | 7 | htp --check 33 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| dronet_sb | **b4** | 0.183 (b4) | 1.618 | 2.612 | 0.0041 / 0.0041 / 0.0041 | 0.0067 (A8 new) | 0.0200 | 7 | htp --check 33 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| dronet_sc | **b4** | 0.275 (b4) | 1.181 | 4.031 | 0.0037 / 0.0037 / 0.0037 | 0.0082 (A8 new) | 0.0200 | 7 | htp --check 33 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| dronet_sd | **b4** | 0.397 (b4) | 1.351 | 4.923 | 0.0069 / 0.0069 / 0.0069 | 0.0112 (A8 new) | 0.0223 | 7 | htp --check 33 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| dronet_se | **b4** | 0.593 (b4) | 2.247 | 7.438 | 0.0250 / 0.0250 / 0.0250 | 0.0489 (A8 new) | 0.0978 | 7 | htp --check 33 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| dronet_sf | **b4** | 0.744 (b4) | 2.429 | 7.406 | 0.0076 / 0.0076 / 0.0076 | 0.0148 (A8 new) | 0.0295 | 7 | htp --check 33 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| dronet_sg | **b4** | 0.858 (b4) | 3.052 | 9.763 | 0.0070 / 0.0070 / 0.0070 | 0.0085 (A8 new) | 0.0200 | 7 | htp --check 33 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| fastdepth | **b4** | 18.262 (b4) | 28.925 | 148.835 | 0.0002 / 0.0002 / 0.0002 | 1.0079 (A8 new) | 2.0157 | 62 | htp --check 89 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| mlp_control | **b4** | 0.008 (b4) | 0.567 | 1.152 | 0.0368 / 0.0368 / 0.0368 | 0.0807 (A8 new) | 0.1613 | 3 | htp --check 5 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| mlp_control_sa | **b1** | 0.001 (b1) | 0.517 | 1.529 | 0.0045 / 0.0045 / 0.0045 | 0.0095 (A8 new) | 0.0200 | 3 | htp --check 5 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| mlp_control_sd | **b4** | 0.007 (b4) | 0.323 | 1.550 | 0.0368 / 0.0368 / 0.0368 | 0.0807 (A8 new) | 0.1613 | 3 | htp --check 5 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| mlp_control_sf | **b4** | 0.016 (b4) | 0.326 | 1.883 | 0.0144 / 0.0144 / 0.0144 | 0.0339 (A8 new) | 0.0678 | 3 | htp --check 5 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| yolov8_nano | **htp** | 7.628 (b4) | 7.256 | 45.968 | 0.0135 / 0.0135 / 0.0136 | 0.2203 (A8 new) | 0.4406 | 5 | htp --check 243 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| yolov8_nano_sc | **b4** | 5.027 (b4) | 5.444 | 32.458 | 0.0151 / 0.0151 / 0.0149 | 0.2525 (A8 new) | 0.5050 | 5 | htp --check 243 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| yolov8_nano_se | **htp** | 10.122 (b4) | 9.257 | 62.095 | 0.0126 / 0.0126 / 0.0126 | 0.2135 (A8 new) | 0.4270 | 5 | htp --check 243 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| yolov8_nano_sf | **htp** | 13.801 (b4) | 11.455 | 84.941 | 0.0124 / 0.0124 / 0.0125 | 0.2087 (A8 new) | 0.4175 | 5 | htp --check 243 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |
| yolov8_nano_sh | **htp** | 26.916 (b4) | 20.958 | 148.157 | 0.0122 / 0.0122 / 0.0124 | 0.1858 (A8 new) | 0.3716 | 5 | htp --check 243 NPU ops, all 0 mismatches; kern_ref --check mismatches=0 |

The ViPlanner row of legged_nav is the labelled vendor-kernel unit (below). aocl is correct everywhere but never fastest (6-20x slower than neon b4), so no G kind is offered.

### Per cell: ratio = median A(ROS 2) / median A(XPU-RT) (> 1 favours XPU-RT), new (A9) vs old (scalar codegen, CPU only)

| cell | solve | default new [95 % CI] | default old | tuned new [95 % CI] | tuned old | A7 vendor (as run) | A(XPU-RT) ms default / tuned session | A(ROS) ms default / tuned |
|---|---|---|---|---|---|---|---|---|
| 3net | OPTIMAL | 2.250 [1.912, 2.589] | 1.175 | 0.859 [0.762, 0.904] | 0.414 | 0.001 | 9.46 / 9.53 | 21.27 / 8.18 |
| control_mix | OPTIMAL | 1.669 [1.632, 2.289] | 1.827 | 1.035 [1.009, 1.183] | 0.681 | 0.004 | 6.82 / 6.99 | 11.38 / 7.23 |
| depth_contended | OPTIMAL | 1.893 [1.713, 2.458] | 3.177 | 4.037 [3.534, 4.168] | 1.370 | 0.008 | 6.11 / 6.04 | 11.56 / 24.38 |
| perception_heavy | OPTIMAL | 2.078 [1.959, 2.166] | 2.782 | 0.897 [0.795, 1.051] | 0.931 | 0.002 | 16.80 / 16.73 | 34.92 / 15.00 |
| saturation | OPTIMAL | 2.094 [1.997, 2.623] | 0.827 | 0.873 [0.831, 0.972] | 0.277 | 0.001 | 12.30 / 11.98 | 25.76 / 10.46 |
| scale_ladder | OPTIMAL | 2.651 [1.195, 3.478] | 1.540 | 1.655 [1.473, 2.431] | 1.639 | 0.039 | 3.54 / 3.40 | 9.39 / 5.63 |
| tight_loop_hot | OPTIMAL | 1.464 [0.844, 5.167] | 1.792 | 2.524 [2.156, 4.400] | 3.300 | 0.096 | 0.90 / 0.95 | 1.32 / 2.39 |
| legged_nav | OPTIMAL | 7.037 [6.963, 9.633] | - | 2.062 [0.949, 2.132] | - | - | 140.09 / 140.29 | 985.78 / 289.28 |

### Periodic deadline misses (totals over each arm's 5 runs; periodic instances in brackets)

| cell | XPU-RT (default session) | default ROS 2 | XPU-RT (tuned session) | tuned ROS 2 | XPU-RT shed/skipped entries (both sessions) |
|---|---|---|---|---|---|
| 3net | 0 (505) | 0 (505) | 0 (505) | 0 (505) | 0 / 0 |
| control_mix | 0 (955) | 0 (955) | 0 (955) | 720 (955) | 0 / 0 |
| depth_contended | 0 (20) | 0 (20) | 0 (20) | 0 (20) | 0 / 0 |
| perception_heavy | 5 (1380) | 0 (1380) | 5 (1380) | 0 (1380) | 0 / 0 |
| saturation | 39 (1675) | 98 (1675) | 1 (1675) | 79 (1675) | 0 / 0 |
| scale_ladder | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 / 0 |
| tight_loop_hot | 2 (205) | 3 (205) | 1 (205) | 178 (205) | 0 / 0 |
| legged_nav | 0 (285) | 281 (285) | 0 (285) | 272 (285) | 0 / 0 |

### Placement

| cell | XPU-RT schedule (kind+width: jobs) | tuned ROS 2 (A6 on the selected backends) |
|---|---|---|
| 3net | mlp_control=B4:66+L2:1 dronet=B4:33+L2:1 yolov8_nano=B4:1 | yolov8_nano=htp dronet=neon:B0-3x4 mlp_control=neon:L4-7x4 |
| control_mix | mlp_control_sd=B2:175+H1:3+L2:1+L1:1 dronet_se=B4:9+B2:2 yolov8_nano_sc=B4:1 | yolov8_nano_sc=neon:B0-3x4 dronet_se=neon:L4-7x4 mlp_control_sd=neon:B0-1x2 |
| depth_contended | fastdepth=B4:2 dronet_sf=B4:2 yolov8_nano_sc=B4:1 | fastdepth=neon:B0-3x4 yolov8_nano_sc=neon:L4-7x4 dronet_sf=neon:B0-3x4 |
| perception_heavy | mlp_control_sd=B2:264+L2:5+H1:5+L1:2 yolov8_nano_sf=B4:1 | yolov8_nano_sf=htp mlp_control_sd=neon:B0-1x2 |
| saturation | mlp_control_sf=B4:263+L2:16+H1:6 dronet_sf=B4:49+H1:1 yolov8_nano_se=B4:1 | yolov8_nano_se=htp dronet_sf=neon:B0-3x4 mlp_control_sf=neon:L4-7x4 |
| scale_ladder | dronet_sb=H1:1 dronet_sc=L2:1 dronet_sd=B2:1 dronet_se=B1:1 dronet_sf=B1:1 dronet_sg=B2:1 | dronet_sg=neon:B0-3x4 dronet_sf=neon:L4-7x4 dronet_se=neon:B0-3x4 dronet_sd=neon:B0-3x4 dronet_sc=neon:B0-3x4 dronet_sb=neon:B0-3x4 |
| tight_loop_hot | mlp_control_sd=B2:28+L1:1 mlp_control_sf=B4:8+L2:1 dronet_sc=B2:1+B4:1 dronet_se=B2:1 dronet_sd=B4:1 | dronet_se=neon:B0-3x4 dronet_sd=neon:L4-7x4 dronet_sc=neon:B0-3x4 mlp_control_sf=neon:B0-3x4 mlp_control_sd=neon:B0-1x2 |
| legged_nav | loco=B4:50 viplanner=H1:5 da2_depth=H1:2 clipseg=H1:1 | viplanner=qnn da2_depth=htp clipseg=htp loco=neon:B0-3x4 |

Old = the sweep's VENTUNO cells (results/cells_cpsat_{default,tuned}_ros.csv, scalar codegen kernels, CPU only).
Absolute XPU-RT makespan A (median, ms), old -> new: 3net 390.7 -> 9.46, control_mix 161.3 -> 6.82, depth_contended
92.7 -> 6.11, perception_heavy 325.3 -> 16.80, saturation 800.1 -> 12.30, scale_ladder 26.4 -> 3.54,
tight_loop_hot 5.63 -> 0.90 (default sessions). Old A7 vendor arm A(ROS 2 + QNN/ORT) medians, not paired with the new
runs: 3net 0.565, control_mix 0.576, depth_contended 0.768, perception_heavy 0.678, saturation 0.880, scale_ladder
0.991, tight_loop_hot 0.605 ms. Read side by side, the vendor stack (QNN HTP W8A8 / fp16, ORT for the MLPs) is still
~7-25x faster on these cells than our best own stack; the A9 port closes 40x of the old gap, not all of it.

## legged_nav (A9 kinds + the Q277 vendor-kernel unit)
| network | neon best | H unit, ms (in walker) | selected (tuned ROS 2) |
|---|---|---|---|
| loco (5-step student) | B4 7.57 ms | none (ddpm on CPU kinds) | neon B4 |
| viplanner | B4 130.9 ms | ViPlanner: QAIRT W8A8 vendor-kernel unit 5.19 (our exact htp 46.5) | ViPlanner: QAIRT W8A8 vendor-kernel unit |
| da2_depth | B4 300.2 ms | htp 159.9 | htp |
| clipseg | B4 280.2 ms | htp 137.7 | htp |
XPU-RT: 0 misses in 10 runs (285 periodic instances per arm), A 140.1 ms; default ROS 2 (CPU only, one worker per
node) misses 281 / 285 (A 985.8 ms); tuned ROS 2 misses 272 / 285 (A 289.3 ms): its unpinned NPU proxy threads
land on the A78Cs and the 50 Hz student on the A78C team misses its 20 ms deadline.

## Findings
- The NPU lane is used where it pays: XPU-RT put every legged_nav perception job on H; in the 7 sweep cells CP-SAT
  put the yolov8 rungs on the A78C team (B4) and used H only for a few control jobs, because the in-walker H profile
  (proxy and CPU-fallback ops on an A55, htp per-call cost 0.3-0.6 ms) is slower than B4, whereas tuned ROS 2 picks
  htp from the standalone selection (htp proxy on an A78C) for 4 yolov8 rungs.
- Default ROS 2 ratios rise on the new stack in 3net, saturation, scale_ladder (2.1-2.7) and fall in control_mix,
  depth_contended, perception_heavy and tight_loop_hot (1.5-2.1, all still > 1); geomean over the 7 cells 1.98
  (old 1.71). Tuned ROS 2: geomean 1.42 (old 0.92), with depth_contended 4.0 and tight_loop_hot 2.5 favouring XPU-RT
  and 3net, perception_heavy, saturation at 0.86-0.90; tuned ROS 2 misses heavily in control_mix (720 / 955) and
  tight_loop_hot (178 / 205). legged_nav adds 7.0 (default) and 2.1 (tuned).
- XPU-RT misses: perception_heavy 1 mlp_control_sd instance per run (planned 0); saturation one run with 33 + 6
  (the other 9 runs 0-1); tight_loop_hot 1-2 per 5 runs. Reported, not repeated.
- Planned vs measured: 3net yolov8 on B4 planned 7.68 ms, measured 9.4 ms (the A78C team after the idle gap of the
  hyperperiod, alongside L2 jobs); the solver's back-to-back profiles under-predict cold starts.

## Files
selection: results/selection_table.csv, results/selection_table_legged.csv; cells: results/cells_cpsat_default_ros.csv,
results/cells_cpsat_tuned_ros.csv (miss columns = 5-run totals, solve_status, xpurt_placement, ros_placement, old
ratios); per-run metrics results/<cell>/metrics_{default,tuned}.json; traces results/<cell>/; specs specs/; walker
models / tables walker/; solves solve/<cell>/; profiles profile/; builds builds/; scripts scripts/, board/, ros/;
PROVENANCE.txt. Code: ModelBlaster vsros-a9-ventuno (/scratch2/dima/vsros_sweep/a9_ventuno/modelblaster), XPU-RT
vsros-a9-ventuno (/scratch2/dima/vsros_sweep/a9_ventuno/xpurt); local, not pushed.

## A12 paired session and follow-ups (A12, A12b, A13a, A14, A15, A16, A17, A19, A20, A22) — PRELIMINARY

Supersedes the unpaired A9 ratios above (kept as "one HTP lane, proxy on CPU 7" sensitivity). Every ratio below comes
from one paired session per cell: 5 rounds, each round runs the five arms (A9 XPU-RT, default ROS 2, tuned ROS 2, A7
vendor ROS 2, A10 XPU-RT + QNN kernels) in an order rotated per round, one vq_lock hold per arm run; legged_nav has
only our three arms (no vendor builds of its networks).

What changed before the session:
- **FastDepth (A12/A14)**: trained ckpt_epoch12, SKIPS=1, 224x224, A14 nyu_224 bank. NYU val (654) d1 / rel: fp32
  0.7836 / 0.1953, our int8 0.7826 / 0.1956 (neon and htp byte-identical to kern_ref), QNN w8a8 0.7608 / 0.2027,
  QNN fp16 0.7836 / 0.1953. Ours: 297 ms on A78C x4 (conv2d_grouped on the reference kernel is 77 % of it), QNN w8a8
  0.63 ms / fp16 2.27 ms. depth_contended keeps its periods (0 planned misses, A14 rule).
- **mlp_control / _sd fp32 (A13a)**: our fp32 plans (byte-identical to the mlp agent's), rel-L2 3.4e-6; rungs _sa/_sf
  int8 on the A11 real-rollout bank.
- **HTP proxy (A12/A12b)**: A9 proxy hart 16 on CPU 2 with the CPU-fallback ops inline there (measured best;
  a separate fallback thread costs one futex hand-over per op); yolov8_nano H 9.08 -> 6.92 ms (standalone 7.26),
  dronet 6.43 -> 2.03, fastdepth 1916 -> 287 ms. Solver cores B 0,1,3 / L 4-7. Our htp has no concurrent sessions:
  one HTP lane. A10: proxies on CPUs 3,2,1,0,7,6 (A78C 3 / 2 equal: yolov8_nano_sc 0.51 / 0.50 ms; A55 7: 0.80),
  lanes = max(2, A7 HTP nodes), --qnn-poll-us 9999, concurrent periodic lane profiles.
- **Periodic-form profiles (A12)** for every kind (no kind needed the cold-delta fallback); every cell re-solved with
  CP-SAT warm-best (all OPTIMAL, 0 planned misses).
- **Vendor selection (A15 + A17)**: w8a8 recalibrated on the 32-sample banks; A17 absolute bars select w8a8 for the
  yolov8 rungs and dronet_sb/sd/sf/sg, fp16 for dronet/dronet_se (w8a8 pooled rel-L2 0.073) and fastdepth
  (w8a8 d1 0.7608 < 0.7636); ORT fp32 for the MLPs. Every one of our builds passes its A17 bar.
- **ROS 2 pools (A19)**: the tuned arm's team master now blocks after a bounded spin (helpers already did).
- **legged_nav (A20/A22)**: our static W8A8 ViPlanner (htp-vipl-w8a8 375a39e4, CAL-W S1) replaces the QAIRT unit;
  our htp holds at most two of the three legged arenas per process, so (A22) q8 ViPlanner + DA-V2 on H, CLIPSeg on
  the A78C kinds only, with the limit in CP-SAT (XPURT_ARENA_LIMIT); ROS 2 arms one process per node (S2), htp share
  mode. The A12 legged runs with the QAIRT ViPlanner are kept as superseded (off-trail calibration failure).

### A12 paired session: ratios median A(numerator) / median A(denominator), 5 runs per arm, arm order rotated per round

| cell | default ROS 2 / A9 XPU-RT | tuned ROS 2 / A9 XPU-RT | A7 vendor ROS 2 / A10 XPU-RT+QNN (scheduling only) | A7 / A9 (whole stacks) | A10 / A9 | A9 unpaired (superseded): default / tuned |
|---|---|---|---|---|---|---|
| 3net | 2.184 [1.908, 2.377] | 0.934 [0.806, 1.355] | 1.102 [0.570, 1.371] | 0.077 [0.055, 0.096] | 0.070 [0.061, 0.136] | 2.250 / 0.859 |
| control_mix | 1.789 [1.294, 2.335] | 0.994 [0.719, 1.147] | 0.641 [0.401, 1.676] | 0.075 [0.054, 0.133] | 0.117 [0.067, 0.177] | 1.669 / 1.035 |
| depth_contended | 1.439 [1.174, 1.653] | 3.157 [2.576, 3.608] | 1.306 [0.935, 5.544] | 0.087 [0.062, 0.368] | 0.066 [0.054, 0.077] | 1.893 / 4.037 |
| perception_heavy | 2.774 [2.400, 2.926] | 0.926 [0.801, 1.185] | 0.757 [0.556, 1.277] | 0.044 [0.038, 0.073] | 0.058 [0.050, 0.079] | 2.078 / 0.897 |
| saturation | 2.611 [2.144, 2.873] | 1.005 [0.876, 1.291] | 0.659 [0.547, 2.016] | 0.057 [0.048, 0.175] | 0.087 [0.075, 0.095] | 2.094 / 0.873 |
| scale_ladder | 2.225 [0.863, 3.300] | 1.016 [0.811, 1.369] | 0.578 [0.432, 0.718] | 0.204 [0.171, 0.266] | 0.352 [0.277, 0.498] | 2.651 / 1.655 |
| tight_loop_hot | 5.695 [1.122, 6.635] | 3.410 [2.598, 6.200] | 0.403 [0.324, 2.072] | 0.593 [0.436, 3.044] | 1.469 [1.111, 1.629] | 1.464 / 2.524 |
| legged_nav | 0.943 [0.937, 1.033] | 0.278 [0.130, 0.299] | - | - | - | 7.037 / 2.062 |

geomean default/A9 over 7 cells: 2.441
geomean tuned/A9 over 7 cells: 1.378
geomean A7/A10 over 7 cells: 0.727
geomean A7/A9 over 7 cells: 0.106
geomean A10/A9 over 7 cells: 0.146

### Median A (ms) and periodic misses (5-run totals; periodic instances in brackets)

| cell | A9 XPU-RT | A10 XPU-RT+QNN | default ROS 2 | tuned ROS 2 | A7 vendor ROS 2 |
|---|---|---|---|---|---|
| 3net | 9.21 ms, 0 (505) | 0.65 ms, 0 (505) | 20.12 ms, 27 (505) | 8.60 ms, 0 (505) | 0.71 ms, 0 (505) |
| control_mix | 6.95 ms, 0 (955) | 0.81 ms, 0 (955) | 12.43 ms, 2 (955) | 6.90 ms, 362 (955) | 0.52 ms, 0 (955) |
| depth_contended | 8.00 ms, 0 (20) | 0.53 ms, 0 (20) | 11.51 ms, 9 (20) | 25.25 ms, 5 (20) | 0.69 ms, 0 (20) |
| perception_heavy | 14.44 ms, 0 (1380) | 0.83 ms, 0 (1380) | 40.04 ms, 0 (1380) | 13.37 ms, 0 (1380) | 0.63 ms, 0 (1380) |
| saturation | 11.85 ms, 0 (1675) | 1.03 ms, 0 (1675) | 30.93 ms, 0 (1675) | 11.90 ms, 0 (1675) | 0.68 ms, 0 (1675) |
| scale_ladder | 4.68 ms, 0 (0) | 1.65 ms, 0 (0) | 10.41 ms, 0 (0) | 4.75 ms, 0 (0) | 0.95 ms, 0 (0) |
| tight_loop_hot | 0.64 ms, 4 (205) | 0.94 ms, 0 (205) | 3.66 ms, 60 (205) | 2.19 ms, 146 (205) | 0.38 ms, 85 (205) |
| legged_nav | 1041.95 ms, 0 (285) | - | 982.34 ms, 280 (285) | 289.14 ms, 250 (285) | - |

### int8 / build accuracy per arm (A17 bars), next to the ratios

| network | our build (A9 XPU-RT, default / tuned ROS 2) | vendor build (A7, A10) |
|---|---|---|
| dronet | ours int8 (k3ir dynamic per-row): 0.0322 (pass, bar <= 0.05) | vendor QNN HTP fp16: 0.0023 (pass) |
| dronet_sb | ours int8 (k3ir dynamic per-row): 0.0051 (pass, bar <= 0.05) | vendor QNN HTP w8a8: 0.0169 (pass) |
| dronet_sc | ours int8 (k3ir dynamic per-row): 0.0067 (pass, bar <= 0.05) | vendor QNN HTP fp16: 0.0012 (pass) |
| dronet_sd | ours int8 (k3ir dynamic per-row): 0.0059 (pass, bar <= 0.05) | vendor QNN HTP w8a8: 0.0127 (pass) |
| dronet_se | ours int8 (k3ir dynamic per-row): 0.0322 (pass, bar <= 0.05) | vendor QNN HTP fp16: 0.0023 (pass) |
| dronet_sf | ours int8 (k3ir dynamic per-row): 0.0079 (pass, bar <= 0.05) | vendor QNN HTP w8a8: 0.0147 (pass) |
| dronet_sg | ours int8 (k3ir dynamic per-row): 0.01 (pass, bar <= 0.05) | vendor QNN HTP w8a8: 0.0146 (pass) |
| fastdepth | ours int8 (k3ir; depthwise fp16): 0.7826 (pass, bar >= 0.7636) | vendor QNN HTP fp16: 0.7836 (pass) |
| mlp_control | ours fp32 (A13a): 3.4e-06 / 1e-06 (pass, bar <= 0.05 / <= 0.05) | vendor ORT CPU fp32 |
| mlp_control_sa | ours int8 (k3ir, A11 bank): 0.0027 / 0.0035 (pass, bar <= 0.05 / <= 0.05) | vendor ORT CPU fp32 |
| mlp_control_sd | ours fp32 (A13a): 3.4e-06 / 1e-06 (pass, bar <= 0.05 / <= 0.05) | vendor ORT CPU fp32 |
| mlp_control_sf | ours int8 (k3ir, A11 bank): 0.012 / 0.01 (pass, bar <= 0.05 / <= 0.05) | vendor ORT CPU fp32 |
| yolov8_nano | ours int8 (k3ir dynamic per-row): 17.23 (pass, bar >= 15.98) | vendor QNN HTP w8a8 (A15 32-sample calib): 16.83 (pass) |
| yolov8_nano_sc | ours int8 (k3ir dynamic per-row): 12.82 (pass, bar >= 11.52) | vendor QNN HTP w8a8 (A15 32-sample calib): 12.08 (pass) |
| yolov8_nano_se | ours int8 (k3ir dynamic per-row): 20.93 (pass, bar >= 19.92) | vendor QNN HTP w8a8 (A15 32-sample calib): 20.33 (pass) |
| yolov8_nano_sf | ours int8 (k3ir dynamic per-row): 24.3 (pass, bar >= 23.37) | vendor QNN HTP w8a8 (A15 32-sample calib): 23.87 (pass) |

### Reading (A12 paired)
- Our stack vs ROS 2 on the same kernels: default ROS 2 / A9 XPU-RT geomean 2.44 over the 7 cells (every cell > 1);
  tuned ROS 2 / A9 geomean 1.38 (parity in 3net, control_mix, perception_heavy, saturation, scale_ladder; 3.2 / 3.4
  in depth_contended / tight_loop_hot). XPU-RT misses 4 of 205 periodic instances in tight_loop_hot and none
  elsewhere; tuned ROS 2 misses 362 / 955 (control_mix) and 146 / 205 (tight_loop_hot).
- Scheduling only (same vendor kernels): A7 ROS 2 / A10 XPU-RT+QNN geomean 0.73 — the A10 walker is slower than the
  ROS 2 vendor arm in 5 of 7 cells (QNN lanes with dedicated proxies, still serialized per lane; ROS 2 overlaps the
  host-side cost of each call). tight_loop_hot: A7 misses 85 / 205, A10 0.
- Whole stacks: A7 vendor / A9 geomean 0.106 — the vendor kernels (QNN HTP) remain ~9x faster than our own stack on
  these cells (A10 / A9 0.146), except tight_loop_hot (A10 / A9 1.47).
- legged_nav (A22): XPU-RT 0 misses vs 280 / 250 of 285 for default / tuned ROS 2, but its makespan is 1042 ms
  (CLIPSeg confined to one A78C core by the arena limit) against 289 ms for tuned ROS 2 (CLIPSeg on the htp in its
  own process): ratio 0.94 / 0.28. The arena fix (shared arena pool) is queued as a best-stack row.
- A16 audit: both walkers are static programs (per-hart ordered lists, predecessor waits on table entries, roots
  time-gated), static-cyclic over the hyperperiod (one warm-up table, then one measured hyperperiod), gangs per CPU
  set (widths 1-3 on B in A9), HTP lanes as proxy harts (A9 one lane, A10 2/3/6).
