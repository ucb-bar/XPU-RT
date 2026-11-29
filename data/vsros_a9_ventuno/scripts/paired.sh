#!/bin/bash
# A12 paired VENTUNO session for one cell: 5 rounds; each round runs the five arms, in an order rotated per round:
#   x9  A9 XPU-RT (k3ir mm walker, our kernels, htp lane proxy on CPU 2)
#   rd  default ROS 2 (A5: neon k3ir, one unpinned worker per node)
#   rt  tuned ROS 2 (A6 on the selected backends)
#   r7  A7 vendor ROS 2 (QNN HTP / ORT CPU, A15 selections)
#   x10 A10 XPU-RT + vendor QNN kernels (several HTP lanes, A12b)
# One vq_lock hold per arm run (holds short; the arm order inside each round is kept).
A=/scratch2/dima/vsros_sweep/a9_ventuno; P=/scratch2/dima/k3_rt/venv/bin/python; export PATH=/usr/local/bin:/usr/bin:/bin VQ_A9=1
FAM=$1; R="ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q"; D=/home/arduino/vq/vsros/a9; O=$D/results_a12/$FAM
export VQ_A9_CORES="B=0,1,3;L=4,5,6,7"
TUN=$($P $A/scripts/mk_a9.py tuned $FAM); DEF=$($P $A/scripts/mk_a9.py default $FAM)
N7=""; PROXYFLAGS=""; ARMS=(x9 rd rt r7 x10)
if [ $FAM = legged_nav ]; then ARMS=(x9 rd rt)        # no vendor builds of the legged networks in A7 / A10
else N7=$($P $A/scripts/rt_nets_a15.py $FAM); source $A/a10x/cells/$FAM/env.sh; fi
export VQ_A9_CORES="B=0,1,3;L=4,5,6,7"
L=$A/results_a12/$FAM; mkdir -p $L; echo "$TUN" > $L/nets_tuned.txt; echo "$DEF" > $L/nets_default.txt; echo "$N7" > $L/nets_a7.txt
echo "$PROXYFLAGS" > $L/a10_flags.txt
for d in walker ros board specs a10x; do rsync -a -e "$R" $A/$d/ arduino@127.0.0.1:$D/$d/; done
$R arduino@127.0.0.1 "mkdir -p $O"
H=$($P -c "import json;print(json.load(open('$A/specs/$FAM.json'))['horizon_ms'])")
TMO=$($P -c "print(int(max(120, 3*$H/1000 + 90)))")
echo $TMO > $L/tmo.txt
rsync -a -e "$R" $L/ arduino@127.0.0.1:$O/
run_arm() {  # ARM I
  local a=$1 i=$2 T=a9p_${FAM}_$1_r$2
  /scratch/dima/ventuno/scripts/vq_lock.sh $T "bash $D/board/parm.sh $FAM $a $i" > /dev/null
  echo "$FAM $a r$i $(grep -vE '^LOCK_HELD' /scratch/dima/ventuno/logs/$T.log | grep -E 'rc=|RESULT|ROS_RC|rror' | head -3 | tr '\n' ' ' | cut -c1-200)"
}
NA=${#ARMS[@]}
for i in 1 2 3 4 5; do
  for ((k=0; k<NA; k++)); do run_arm ${ARMS[$(( (k + i - 1) % NA ))]} $i; done
done
$R arduino@127.0.0.1 "docker ps -q | wc -l"
rsync -a -e "$R" arduino@127.0.0.1:$O/ $L/
echo "PAIRED_DONE $FAM"
