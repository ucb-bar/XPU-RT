# sims/forest_dog environment. Copy, fill in the paths, and source before running the harness.
# Defaults in the comments are garden's locations.

# Isaac Sim 5.1.0 / Isaac Lab 0.54.3 python with torch, transformers and ultralytics
# (garden: /scratch2/dima/miniforge3/envs/xpurt/bin/python).
export ISAAC_PY=${ISAAC_PY:?set ISAAC_PY}
export FD_DATA=${FD_DATA:?set FD_DATA}       # fetched data (tools/fetch_data.sh) and run outputs
export F2_INSTALLED_ISAACLAB=1          # Isaac Lab is installed in that python

# riskybird-sim checkout at branch forest-trail (scene, layout, people, collision model, vendored Isaac Lab tasks).
export RISKYBIRD_SIM=${RISKYBIRD_SIM:?set RISKYBIRD_SIM}
export RB_FOREST2=$RISKYBIRD_SIM/riskybird_sim/forest/forest2
export FPR_CODE=$RISKYBIRD_SIM/riskybird_sim/forest

# Forest assets (polyhaven + nvveg + prepared/ + catalog.json); see riskybird-sim README "Forest trail" > Assets.
export RB_FOREST_ASSETS=${RB_FOREST_ASSETS:-/scratch2/dima/forest_photoreal/assets}
export RB_FOREST_CACHE=${RB_FOREST_CACHE:-$FD_DATA/fpr_cache}   # baked trail textures per layout (written here)

# forest_ground_v2 cache: layouts, collider shells, rendered-mesh samples (built by fg/fg2/build_all.py).
export FG_ROOT=${FG_ROOT:-/scratch2/dima/forest_ground}
export FG_MESHES=${FG_MESHES:-$FG_ROOT/cache/meshes}

# Data fetched by tools/fetch_data.sh into FD_DATA.
export VIP_ROOT=$FD_DATA/viplanner_src         # github.com/leggedrobotics/viplanner @ 6fcf3c6 (BSD-3)
export VIP_MODEL=$FD_DATA/viplanner            # model.pt (md5 5627f0c0...) + model.yaml from the ViPlanner README
export VIP_VOX_CACHE=$FD_DATA/vox              # GT-semantics voxel cache per trail (built on first use)
export DL_REPO=$FD_DATA/DiffuseLoco            # github.com/HybridRobotics/DiffuseLoco @ 4d43b0e (model class only; no licence: not redistributed)
export FD_STUDENT=$FD_DATA/go1/dlm_fused.pt    # Go1 diffusion locomotion policy trained with the DiffuseLoco method
export FD_TEACHERS=$FD_DATA/go1/teachers.json  # Go1 PPO skill teachers (stand/walk/trot/curve/turn)
export YOLO_WEIGHTS=$FD_DATA/yolov8n.pt
export HF_HOME=$FD_DATA/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # CLIPSeg rd64-refined, Depth Anything V2 metric outdoor S

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}

# Board in the loop (vipcl.py --board, board/). Defaults are garden's.
export QAIRT_SDK=${QAIRT_SDK:-/scratch2/dima/misc_sw/qualcomm/qairt/2.45.0.260326}   # QAIRT 2.45 host SDK
export QNN_IMAGE=${QNN_IMAGE:-qnn-convert}       # QAIRT host tools image, built from board/Dockerfile
export DOCKER=${DOCKER:-sudo -n docker}          # docker needs sudo on garden
export VQ_DATA=${VQ_DATA:-$FD_DATA/vq}           # exported networks, calibration inputs, context binaries, job files
export VQ_REF_RUN=${VQ_REF_RUN:-$FD_DATA/runs/smoke3}   # GPU run of the README command, with videos of both arms
export ARBITER=${ARBITER:-/scratch2/sam/arbiter/bin/arbiter}   # board arbiter; all board work is queued through it
export VQ_SOCK=${VQ_SOCK:-/tmp/${USER}_vqloop.sock}             # socket the arbiter job serves the session on
export VQ_REMOTE=${VQ_REMOTE:-/home/arduino/vq/${USER}_loop}    # working directory on the board
export VQ_REMOTE_ENV=${VQ_REMOTE_ENV:-/home/arduino/vq/env.sh}  # board-side QAIRT runtime environment
export VQ_REMOTE_QNN_INC=${VQ_REMOTE_QNN_INC:-/home/arduino/vq/qairt-2.45/include/QNN}   # QNN headers on the board

# Walker demo (walker/): the board networks under the XPU-RT scheduler and the canonical walker. Defaults are garden's.
export VQ_WALKER=${VQ_WALKER:-$VQ_DATA/walker}                          # kit, traces, schedules, tables
export VQ_WALKER_REMOTE=${VQ_WALKER_REMOTE:-/home/arduino/${USER}_walker}   # walker build and runs on the board
export VQ_TOOLS=${VQ_TOOLS:-/scratch2/dima/canon_walker/mb_main/harness_k3ir}    # ModelBlaster vq_tools.py / mm_tools.py
export WALKER_MB=${WALKER_MB:-/scratch2/dima/canon_walker/board/stage_vq/src/mb}  # ModelBlaster interp tree the walker builds on
export XPURT_PY=${XPURT_PY:-/scratch2/dima/k3_rt/venv/bin/python}       # python with the scheduler's packages
export VQ_DLM=${VQ_DLM:-/scratch/dima/ventuno/models/dlm}                 # diffusion policy: dlm.onnx, ctx/dlm_fp16.bin, in/lat/*.raw
export VQ_DLM_WIN=${VQ_DLM_WIN:-/scratch2/dima/mb_k3_ports/work/dlm}     # policy walker inputs: win_5.bin sched_5.bin temb.bin
export VQ_OPT=${VQ_OPT:-$VQ_DATA/optrace}                                # HMX/HVX optrace work dir
export VQ_OPT_REMOTE=${VQ_OPT_REMOTE:-/home/arduino/${USER}_opt}         # optrace runs on the board
