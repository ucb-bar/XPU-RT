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
