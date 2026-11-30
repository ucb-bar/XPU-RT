#!/bin/bash
# A7 vendor arm paired with the A9 K3 XPU-RT primary (k3ir mm walker, /root/dima_k3_vsros_a9/run_x.sh, run in place,
# read-only use): per cell 5 blocks, one hold per block = one A7 run + one A9 XPU-RT run, order alternating (odd blocks
# A7 first). Holds: garden queue flock + board /root/dima_k3.lock via guard.sh (idle gate); sleep as long as the hold.
# Outputs -> a7_riscv/results/k3_a9/<cell>/{ros,xpurt}/...
export PATH=/usr/local/bin:/usr/bin:/bin
A=/scratch2/dima/vsros_sweep/a7_riscv; H=root@10.0.3.2; R=/root/dima_vsros_a7/k3a9
SSH="ssh -o BatchMode=yes -o ServerAliveInterval=15"
for cell in ${CELLS:-bimodal saturation scale_ladder 3net control_mix depth_contended perception_heavy tight_loop_hot}; do
  L=$A/results/k3_a9/$cell; mkdir -p $L/ros $L/xpurt
  for b in 1 2 3 4 5; do
    [ -f $L/b$b.DONE ] && continue
    n=a7p_${cell}_b$b
    ros="K3RT_ARM_CFG=$R/cfg/$cell.cfg K3RT_RUN_PREFIX=$R/run/${cell}_r$b timeout -k 5 90 bash /root/dima_vsros_a7/board/run_ros_a7.sh > $R/run/${cell}_r$b.stdout 2>&1; echo ros rc=\$?"
    xp="cd /root/dima_k3_vsros_a9 && timeout -k 5 120 bash run_x.sh $cell $n > $R/run/${n}.xlog 2>&1; echo xp rc=\$?"
    if [ $((b % 2)) = 1 ]; then body="$ros; $xp"; else body="$xp; $ros"; fi
    echo "#!/bin/bash
export K3RT_LOCKED=1
ps -eo pid,user,psr,pcpu,etime,comm --sort=-pcpu | head -8 > $R/run/${cell}_b$b.ps_pre
$body
ps -eo pid,user,psr,pcpu,etime,comm --sort=-pcpu | head -8 > $R/run/${cell}_b$b.ps_post" > /tmp/claude-1172/a7a9_hold.sh
    scp -q /tmp/claude-1172/a7a9_hold.sh $H:$R/run/hold_${cell}_b$b.sh
    t0=$(date +%s)
    flock /scratch2/dima/mb_k3_ports/.board_queue $SSH $H "IDLE_MAX_WAIT_S=60 K3RT_ENVLOG=/root/dima_vsros_a7/logs/env.log timeout 290 /root/dima_k3_vsros/guard.sh bash $R/run/hold_${cell}_b$b.sh" > $L/b$b.hold 2>&1
    rc=$?; hold=$(( $(date +%s) - t0 ))
    scp -q "$H:$R/run/${cell}_r$b.*" "$H:$R/run/${cell}_b$b.ps_*" $L/ros/ 2>/dev/null
    scp -q "$H:/root/dima_k3_vsros_a9/out/$n.*" "$H:/root/dima_k3_vsros_a9/logs/$n.out" $L/xpurt/ 2>/dev/null
    echo "$cell b$b rc=$rc hold=${hold}s $(tr '\n' ' ' < $L/b$b.hold | cut -c1-120)"
    grep -q "ros rc=0" $L/b$b.hold && grep -q "xp rc=0" $L/b$b.hold && touch $L/b$b.DONE
    sleep $hold
  done
done
echo A7A9_DONE
