#!/usr/bin/env bash
# fetch_data.sh FD_DATA [--from-garden USER@HOST] [--link]
#
# Fills FD_DATA with what sims/forest_dog needs and is not in git:
#   viplanner_src/   github.com/leggedrobotics/viplanner @ 6fcf3c6 (BSD-3)                     public, cloned
#   DiffuseLoco/     github.com/HybridRobotics/DiffuseLoco @ 4d43b0e (no licence; model class)   public, cloned
#   viplanner/       ViPlanner release checkpoint model.pt (md5 5627f0c0...) + model.yaml       garden copy
#   go1/             dlm_fused.pt (Go1 diffusion locomotion policy, DiffuseLoco method) and     garden copy
#                    the five PPO skill teachers + teachers.json
#   yolov8n.pt       Ultralytics YOLOv8n (AGPL-3.0)                                              garden copy
#   hf/              CIDAS/clipseg-rd64-refined, depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf
#                    (downloaded with huggingface_hub when online, else garden copy)
#   vox/             GT-semantics voxel cache (optional; rebuilt per trail on first use)
#
# The forest assets (RB_FOREST_ASSETS) and the forest_ground_v2 cache (FG_ROOT) are fetched separately:
# riskybird-sim README "Forest trail" > Assets, and rsync of FG_ROOT/cache from garden.
#
# --link  on garden itself: symlink the garden files instead of copying.
set -euo pipefail
FD=${1:?usage: fetch_data.sh FD_DATA [--from-garden USER@HOST] [--link]}; shift
SRC=""; LINK=0
while [ $# -gt 0 ]; do
  case $1 in --from-garden) SRC=$2; shift 2 ;; --link) LINK=1; shift ;; *) echo "unknown $1"; exit 1 ;; esac
done
# garden locations (read-only)
G_VIPW=/scratch2/kris/forestdog_data/viplanner     # copy of the release checkpoint (the study's copy is owner-only)
G_GO1=/scratch2/dima/diffloco_steer/weights
G_YOLO=/scratch2/dima/misc_sw/XPU-RT/yolov8n.pt
G_HF=/scratch2/kris/forestdog_data/hf/hub
G_VOX=/scratch2/dima/viplanner_forest/cache/vox

mkdir -p "$FD"/{viplanner,go1/teachers,hf/hub,vox,runs,tmp}

clone() {  # clone URL COMMIT DIR
  [ -d "$3/.git" ] || git clone -q "$1" "$3"
  git -C "$3" checkout -q "$2"
}
clone https://github.com/leggedrobotics/viplanner.git 6fcf3c6 "$FD/viplanner_src"
clone https://github.com/HybridRobotics/DiffuseLoco.git 4d43b0e "$FD/DiffuseLoco"

get() {  # get SRC_PATH DEST
  if [ "$LINK" = 1 ]; then ln -sfn "$1" "$2"
  elif [ -n "$SRC" ]; then rsync -a "$SRC:$1" "$2"
  else cp -a "$1" "$2"; fi
}
get $G_VIPW/model.pt "$FD/viplanner/model.pt"
get $G_VIPW/model.yaml "$FD/viplanner/model.yaml"
get $G_GO1/dlm_fused.pt "$FD/go1/dlm_fused.pt"
for s in stand walk trot curve turn; do get $G_GO1/teachers/$s.pt "$FD/go1/teachers/$s.pt"; done
get $G_YOLO "$FD/yolov8n.pt"
python3 - "$FD" <<'EOF'
import json, sys
fd = sys.argv[1]
json.dump({s: f"{fd}/go1/teachers/{s}.pt" for s in ("stand", "walk", "trot", "curve", "turn")}, open(f"{fd}/go1/teachers.json", "w"))
EOF
for m in models--CIDAS--clipseg-rd64-refined models--depth-anything--Depth-Anything-V2-Metric-Outdoor-Small-hf; do
  [ -d "$FD/hf/hub/$m" ] || get $G_HF/$m "$FD/hf/hub/$m"
done
if [ "$LINK" = 0 ] && [ -n "$SRC" ]; then rsync -a "$SRC:$G_VOX/" "$FD/vox/" || echo "vox cache not fetched (rebuilt on first use)"; fi

md5sum "$FD/viplanner/model.pt" | grep -q ^5627f0c0 || { echo "model.pt md5 mismatch"; exit 1; }
echo "FD_DATA ready: $FD"
