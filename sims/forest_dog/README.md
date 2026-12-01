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
| `tools/` | data fetch, job runner with a hang watchdog, GPU-free wait, host idle guard | new / adapted |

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
