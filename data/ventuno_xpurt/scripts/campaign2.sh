#!/bin/bash
# campaign2.sh : W-prio (all stacks) and W-mc (B_d) x 3 runs, after campaign.sh; plus one SCHED_FIFO attempt
cd /scratch/dima/ventuno
until grep -q CAMPAIGN_DONE xpurt/campaign.log; do sleep 10; done
for r in 0 1 2; do
  S="A_d B_d C2_d A_x B_x C2_x"
  timeout 1200 scripts/vq_lock.sh xp_c2_r$r "for s in $S; do bash xpurt/run/camp2.sh \$s $r; done"
done
timeout 300 scripts/vq_lock.sh xp_fifo "cd xpurt/run && ../mb/harness_k3ir/build/k3ir_vq mm --platform vq --models models_vq.txt --tables t0/iso_loco_H.txt --out out/fifo --fifo 10 2>&1 | grep -E 'FIFO|RESULT'; ulimit -r; ulimit -e; cat /proc/sys/kernel/sched_rt_runtime_us"
rsync -a --exclude '*.out' -e "ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q" arduino@127.0.0.1:/home/arduino/vq/xpurt/run/out/ /scratch/dima/ventuno/xpurt/res/
echo CAMPAIGN2_DONE
