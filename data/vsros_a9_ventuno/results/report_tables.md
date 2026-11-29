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
| bimodal |  | - [-, -] | - | - [-, -] | - | - | - / - | - / - |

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
| bimodal |  () |  () |  () |  () |  /  |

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
| bimodal |  |  |
