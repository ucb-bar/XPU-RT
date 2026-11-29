#!/bin/bash
# vsros_sweep K3 driver: for each family, wait for its profiles, then spec -> solve/build/plan -> ROS link -> 5 reps -> analyze
source /scratch2/dima/vsros_sweep/k3/env.sh
cd $VS
FAMS=${FAMS:-"control_mix perception_heavy saturation scale_ladder tight_loop_hot bimodal depth_contended 3net"}
CFG=${CFG:-full}
need() { python3 - "$1" <<'P'
import json,sys
fam=sys.argv[1]
if fam=="3net": print("mlp_control dronet yolov8_nano")
else:
    d=json.load(open(f"/scratch2/dima/xpurt_clean/XPU-RT/data/toplevel/wl_sweep/networks_{fam}_hetero.json")); print(" ".join(d["networks"]))
P
}
for fam in $FAMS; do
  cell=${fam}_$CFG
  [ -f results/$cell/summary.json ] && [ "$(python3 -c "import json;print(json.load(open('results/$cell/summary.json')).get('n_xpcp',0))")" -ge 5 ] && { echo "[$cell] done"; continue; }
  for m in $(need $fam); do
    for k in x100 a100; do for w in 1 2 4 8; do
      until [ -f logs/prof/profile_${m}_${k}_w${w}.log.done ]; do
        grep -q "profiles done" logs/profile_all.out && [ ! -f logs/prof/profile_${m}_${k}_w${w}.log.done ] && { echo "[$cell] PENDING: profile $m $k w$w failed"; continue 4; }
        sleep 30; done
    done; done
  done
  echo "=== [$cell] $(date -Is)"
  $PY mkspecs.py --cfg $CFG --families $fam 2>&1 | grep -v "^wrote"
  $PY scripts/mkcell.py $fam --cfg $CFG 2>&1 | tail -4 || continue
  [ -f bins/$cell/bin_xpurt ] && [ -f bins/$cell/libk3rt.a -o -f bins/$cell/ros2_fam.md5 ] || { echo "[$cell] build missing"; continue; }
  [ -f bins/$cell/ros2_fam.md5 ] || scripts/ros_link.sh $cell 2>&1 | tail -2
  python3 scripts/runblock.py --plan bins/$cell/plan.json --reps 5 2>&1 | grep -v "^guard:" | tail -12
  $PY scripts/analyze.py results/$cell specs/$cell.json
  rm -f bins/$cell/bin_thr
done
echo "=== drive done $(date -Is)"
