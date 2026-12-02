# Forest trail navigation for a quadruped

This directory chains five networks into one navigation stack for a Unitree Go1 on the photoreal forest trail, and
runs it closed loop in Isaac Sim 5.1.0 / Isaac Lab 0.54.3. The scene, the trail layout, the people and the collision
model come from riskybird-sim branch `forest-trail` (`riskybird_sim/forest/`); everything specific to the legged
robot lives here.

## The stack

The trunk camera sits 0.35 m above the ground and renders a 640 x 360 RGB frame with an 89 deg horizontal field of
view. Every 0.1 s, four networks run on the latest frame:

| stage | network | output |
|---|---|---|
| metric depth | Depth Anything V2 metric outdoor Small | z-depth, rescaled per frame from the camera's known height above the ground |
| semantics | CLIPSeg rd64-refined with five prompts (dirt path, forest floor, tree, person, sky) | ViPlanner's semantic classes |
| planner | ViPlanner (release checkpoint) | five path keypoints and a collision probability, toward a goal 5 m ahead on the trail |
| person safety | YOLOv8n at 320 px, persons only | person boxes, ranged with the depth image |

A path follower turns the planned path into a forward speed and a yaw rate at 50 Hz. The YOLO safety layer then
limits that forward speed, based on the nearest person inside a 0.45 m half-width corridor ahead. It slows the robot
linearly from 3 m and stops its forward motion at 1.5 m, the environment's own yield distance, while the planner's
yaw rate still applies (`harness/vip_safety.py`). ViPlanner itself still plans from depth and semantics alone. Finally, a diffusion
locomotion policy turns (forward speed, yaw rate) into joint targets at 50 Hz for a 200 Hz PD loop. This policy was
trained for the Go1 with the DiffuseLoco method (`dlm_fused.pt`); the released DiffuseLoco checkpoint is a different
model, for the CyberDog 2, and it has no steering input.

## Layout

| path | contents | origin |
|---|---|---|
| `harness/vipcl.py` | closed-loop harness: scene, robot, perception, planner, safety layer, outcomes | viplanner_forest study (generated from the forest_ground and diffloco_steer harnesses) |
| `harness/vip_*.py` | ViPlanner wrapper, path follower, perception wrappers, ground-truth semantics | viplanner_forest study |
| `harness/vip_safety.py` | YOLO person safety layer | new |
| `harness/analyze.py` | tables: success with trail-cluster bootstrap CIs, paired differences, safety-layer statistics | viplanner_forest study, extended |
| `fg/` | forest_ground_v2: ground-robot layout, colliders, people with a yield rule, trunk-box obstacle test | forest_ground study |
| `go1/` | Go1 in Isaac Lab, skill teachers, the diffusion policy wrapper | diffloco_steer study |
| `arms/chain.json` | the two arms of the chain study (below) | new |
| `jobs/chain_test.txt` | the held-out job list: test trails 31000-31063, people off and on, two reps | viplanner_forest study's trail set |
| `harness/vip_board.py` | board client and board-backed perception, planner and YOLO wrappers (`--board`) | new |
| `board/` | export and QAIRT build of the board networks, the board server `vqserve`, arbiter session scripts, checks | new |
| `walker/` | the board networks under the XPU-RT scheduler and the canonical walker: kit, jobs, tables, plots, results | new |
| `tools/` | data fetch, job runner with a hang watchdog, GPU-free wait, host idle guard, video pickle to mp4 | new / adapted |

## Setup

1. Check out riskybird-sim at branch `forest-trail` and fetch its forest assets (riskybird-sim README, section
   "Forest trail"). The asset catalog stores absolute paths, so keep the assets where `assets_prep.py` wrote them.
2. Fetch the networks and the forest_ground_v2 cache into a data directory:
   `tools/fetch_data.sh $FD_DATA` (add `--from-garden USER@garden` off garden, `--link` on garden).
3. Copy `env.example.sh`, set `ISAAC_PY`, `RISKYBIRD_SIM`, `FD_DATA` and the asset and cache roots, and source it.
   The python needs torch, transformers and ultralytics next to Isaac Lab (garden: the `xpurt` conda environment).

## Running

One job is one trail and one people setting; every arm x rep is one environment of the same job, with identical
spawns and people.

```sh
source my_env.sh
cd $FD_DATA/runs
$ISAAC_PY $XPU_ROOT/sims/forest_dog/harness/vipcl.py \
  --vip_model $VIP_MODEL --student $FD_STUDENT --teachers @$FD_TEACHERS \
  --env forest_ground_v2 --arms @$XPU_ROOT/sims/forest_dog/arms/chain.json \
  --trail_seed 10001 --pr_split train --reps 1 --speed 0.8 --episode_s 155 --people 1 \
  --cam_period 0.1 --out smoke.jsonl --video_envs 0,1 --chase 1 --video_dir video --headless
```

Each record holds the outcome (success, obstacle, person, off-trail, fall, timeout), progress, the trajectory, the
planner log and, for the safety arm, the YOLO log (`vip.safety`). The held-out pass runs the job list with
`tools/run_jobs.sh jobs/chain_test.txt 3 arms/chain.json $FD_DATA/runs/test`, and
`harness/analyze.py --vp $FD_DATA/runs/test --out chain.md` writes the tables.

## Board in the loop

`--board CMD` runs CLIPSeg, Depth Anything V2, ViPlanner and YOLOv8n on a VENTUNO Q board (Qualcomm QCS8275, Hexagon
HTP v75, QAIRT 2.45) instead of the GPU. The simulation and the diffusion locomotion policy stay on the GPU. `CMD` is a
shell command whose stdin and stdout reach the board server `vqserve` (`board/vqserve.cpp`). This server loads the
four context binaries once and serves the whole episode. Pre- and post-processing run on the host with the same code as in the GPU
run (`harness/vip_board.py`), so only the network execution moves to the board.

At every camera step, the harness sends the segmentation, depth and YOLO inputs as one group. `vqserve` holds the
group until all of it has arrived, then starts each network on its own thread. ViPlanner runs after the group. With
`--board_delay 1` (the default), the harness applies the board's measured execution times in sim time. The person
boxes reach the safety layer when YOLO ends on the board, and the plan reaches the path follower when ViPlanner ends.
The round trip through the link (about 200 ms through garden's tunnel) is logged in `vip.board.link` and not applied.

The board section of `env.example.sh` sets the QAIRT SDK, the container image, the work directory `VQ_DATA` and the
board paths. A session then takes three steps.

1. Build the contexts. `board/export.py` takes its calibration and evaluation frames from the videos of a GPU run of
   the command above (`VQ_REF_RUN`, run with `--video_envs 0,1`), so that run comes first.

   ```sh
   $DOCKER build -t $QNN_IMAGE $XPU_ROOT/sims/forest_dog/board
   $XPU_ROOT/sims/forest_dog/board/build_all.sh
   ```

2. Queue a board session. All board work goes through the board arbiter, whose jobs run as another user; `board/`
   and `$VQ_DATA/models` must therefore be world-readable (`build_all.sh` sets the latter).
   `board/submit_serve.sh [TIMEOUT_S]` prints the job id. The job stages the contexts, rebuilds `vqserve` when its
   source changed, and relays one connection on the unix socket `$VQ_SOCK`.

3. When `$ARBITER tail ID` shows `SERVING on`, run the command above with
   `--board "socat - UNIX-CONNECT:$VQ_SOCK"`. The job ends when the harness disconnects.

Each network uses the precision that keeps its output close to fp32 on 24 held-out frames. The board times are the
median graph execution per frame, run one network at a time.

| network | precision | accuracy against fp32 | board time |
|---|---|---|---|
| CLIPSeg | 8-bit weights, 16-bit activations | 98.8 % of pixels in the same class (8-bit activations: 16.6 %) | 42.7 ms |
| Depth Anything V2 | fp16 | mean relative depth error 0.025 (8-bit: 0.10) | 24.8 ms |
| ViPlanner | 8-bit, decoder and outputs 16-bit, activation ranges widened 1.25x | 2.5 cm mean keypoint error | 4.2 ms |
| YOLOv8n | 8-bit | 22 of 22 person detections | 1.7 ms |

ViPlanner needs two graph changes for the HTP. Its depth mask moves to the host, because the HTP has no quantized
IsInf. In addition, every Expand becomes a multiplication by ones (`board/fix_expand.py`); quantized, the decoder's
goal Expand otherwise comes out blind to the goal. The HTP runs one graph at a time, so the concurrent group takes about
as long as its three networks one after another: 64.8 ms per step in the `vipC_stu` run below.

`board/test_board.py` checks every board network against the host on the held-out frames, and `board/compare.py`
tabulates a GPU run next to a board run. We ran one episode per arm on trail 10001 with people.
`vipC_stu` succeeds in 87.8 s on both, with a median applied board delay of 69.4 ms. `vipCY_stu` succeeds in 100.0 s
on the GPU and in 100.5 s with the board in the loop, halted for 0.5 s on both.

## Through the XPU-RT walker

`walker/` runs the four board networks under the XPU-RT scheduler and the canonical walker (`runtime/walker`) on the
same board. Each network is one whole QNN context on the HTP (the walker's `qrun` unit), fed the same held-out camera
frame every period, so this run measures timing; the closed loop stays with `--board`. ViPlanner instance k waits for
CLIPSeg and Depth Anything V2 instance k, as in the closed loop.

The walker's isolated profile on the HTP is 42.9 ms for CLIPSeg, 24.5 ms for Depth Anything V2, 5.3 ms for ViPlanner and
1.2 ms for YOLOv8n, so the four networks keep the HTP busy for 73.9 ms of every 100 ms frame. Three tables run on it,
each for 200 frames, three times, interleaved:

- **baseline**: one HTP lane per network, with every job released with the frame. The HTP decides the order, as with
  four independent processes calling QNN.
- **xpurt**: the XPU-RT schedule with every deadline at the 100 ms frame period (`walker/results/forest_dog_vq.json`).
- **xpurt_y10**: the same with a 10 ms deadline on YOLOv8n, the person detector of the safety layer.

| table | YOLOv8n median / max | ViPlanner planned / median / p99 | missed deadlines |
|---|---|---|---|
| baseline | 2.1 / 43.2 ms | - / 71.3 / 72.8 ms | 0 |
| xpurt | 75.8 / 78.3 ms | 72.7 / 74.3 / 76.3 ms | 0 |
| xpurt_y10 | 1.9 / 2.9 ms | 73.9 / 75.6 / 77.8 ms | 0 |

Times are from the frame's release to the end of the job, over 594 measured frames per table. With either XPU-RT
table, every frame runs in the planned order and ends within 2 ms of the plan at the median. The default schedule
minimises the frame's makespan and puts YOLOv8n last, 75.8 ms after the frame. With the 10 ms deadline, the scheduler
moves it first, and the planner ends 1.3 ms later. In the baseline, the HTP usually runs YOLOv8n first, but the order
of CLIPSeg and Depth Anything V2 changes from frame to frame. YOLOv8n also ended after 10 ms in 2 of 594 frames.
`walker/results/gantt_all.png` draws planned against measured execution for three frames of each table, and
`walker/results/response.png` the response time of every network.

To rerun it, set the walker section of `env.example.sh`, stage the contexts once with a `--board` session
(`board/stage_ctx.sh` runs in it), and run:

```sh
W=$XPU_ROOT/sims/forest_dog/walker
$W/kit.sh                      # kit: walker sources, inputs, models file, profiling tables
$W/submit.sh prof              # board: build the walker, profile each network; wait with $ARBITER wait ID
$W/plan.sh                     # profile tree, specs, XPU-RT solves, the three tables
$W/submit.sh run               # board: 3 tables x 3 runs
python3 $W/plot.py $VQ_WALKER $W/results
```

Two later runs add the diffusion policy and look inside each network on the NPU.

- **Policy at 50 Hz** (`walker/results/gantt_loco.png`, `loco_response.png`): the xpurt_y10 table on one NPU lane,
  plus the 5-step diffusion policy every 20 ms on a second lane, at QNN priority 200 or 100. The policy runs on fixed
  inputs, so the run measures timing only.
- **HMX and HVX** (`walker/results/hmx_hvx_share.png`, `hmx_hvx_timeline.png`): one QNN optrace run of each network,
  split into time on the HMX matrix unit, the four HVX vector threads, or both. Tracing slows each network about
  3.5 times, so the plots show shares rather than times.

```sh
$W/loco.sh                                                   # after plan.sh: policy files, fd_loco.models, two tables
WALKER_ARMS="prio200 prio100" WALKER_MODELS=fd_loco.models WALKER_PROXY=16:7,17:6 $W/submit.sh run
python3 $W/plot_loco.py $VQ_WALKER $W/results
$W/optrace/build.sh && $W/optrace/submit.sh                 # optrace contexts; board run
$W/optrace/view.sh && python3 $W/optrace/hmx_hvx.py $VQ_OPT && python3 $W/optrace/plot_hmx_hvx.py $VQ_OPT $W/results
```

## Arms

| arm | perception | safety layer | locomotion |
|---|---|---|---|
| `vipC_stu` | Depth Anything V2 + CLIPSeg -> ViPlanner | none | diffusion policy |
| `vipCY_stu` | Depth Anything V2 + CLIPSeg -> ViPlanner | YOLOv8n | diffusion policy |

Both arms share every job, so the effect of the safety layer is the paired per-trail difference of the two.

## Licences

ViPlanner is BSD-3-Clause. DiffuseLoco carries no licence, so its source and checkpoint stay out of this repository;
`fetch_data.sh` clones the release for the model class. YOLOv8n is AGPL-3.0. The NVIDIA vegetation assets may not be
redistributed and are fetched with riskybird-sim's download scripts.
