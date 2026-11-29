#!/bin/bash
# PREDECLARE A7 on the K3 legged stacks: 5 blocks per family of one A7 ROS 2 run (run_ros_a7s.sh) and one fresh
# primary XPU-RT run (run_x_a7.sh: k3_synth CP-SAT warm-best tables, unchanged walker), order alternating (odd
# blocks ROS 2 first). Every run is one locked hold: garden queue flock + board /root/dima_k3.lock through guard.sh
# (idle gate); sleep as long as the hold afterwards. Outputs -> a7_riscv/results/k3_legged/runs/<name>/
export PATH=/usr/local/bin:/usr/bin:/bin
A=/scratch2/dima/vsros_sweep/a7_riscv; H=root@10.0.3.2; RD=/root/dima_vsros_a7/legged
SSH="ssh -o BatchMode=yes -o ServerAliveInterval=15"
one() {  # name arm fam
  local n=$1 arm=$2 fam=$3 L=$A/results/k3_legged/runs/$1
  [ -f $L/DONE ] && return 0
  mkdir -p $L
  if [ $arm = ros ]; then cmd="bash $RD/board/run_ros_a7s.sh $fam $n"; else cmd="bash $RD/board/run_x_a7.sh $fam $n"; fi
  t0=$(date +%s)
  flock /scratch2/dima/mb_k3_ports/.board_queue $SSH $H "IDLE_MAX_WAIT_S=60 K3RT_RUN_PREFIX=$RD/x/out/$n.g K3RT_ENVLOG=/root/dima_vsros_a7/logs/env.log timeout 295 /root/dima_k3_vsros/guard.sh $cmd" > $L/hold.log 2>&1
  rc=$?; hold=$(( $(date +%s) - t0 ))
  if [ $arm = ros ]; then scp -q -r "$H:$RD/x/out/$n/*" $L/ 2>/dev/null; rm -rf $L/roslog
  else scp -q "$H:$RD/x/out/$n.*" "$H:$RD/x/logs/$n.out" $L/ 2>/dev/null; fi
  scp -q "$H:$RD/x/out/$n.g.*" $L/ 2>/dev/null
  echo "$n rc=$rc hold=${hold}s $(grep -h -E '^RESULT' $L/hold.log | head -3 | cut -c1-160 | tr '\n' ' ')"
  [ $rc = 0 ] && touch $L/DONE
  sleep $hold
  return $rc
}
failed=""
for b in 1 2 3 4 5; do
  for fam in ${FAMS:-legged_nav legged_vla}; do
    if [ $((b % 2)) = 1 ]; then arms="ros cpsat"; else arms="cpsat ros"; fi
    for a in $arms; do one a7_${fam}_${a}_$b $a $fam || failed="$failed a7_${fam}_${a}_$b:$a:$fam"; done
  done
done
for x in $failed; do IFS=: read n a f <<< "$x"; echo "repeat $n"; mv $A/results/k3_legged/runs/$n $A/results/k3_legged/runs/${n}_lost; one $n $a $f; done
echo A7_LEGGED_DONE failed="$failed"
