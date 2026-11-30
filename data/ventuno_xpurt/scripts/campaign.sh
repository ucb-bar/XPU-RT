#!/bin/bash
# campaign.sh : every stack x 3 runs (one locked session per stack and run), skipping sessions already logged
cd /scratch/dima/ventuno
for r in 0 1 2; do for s in A_d B_d C2_d A_x B_x C2_x; do
  [ -f logs/xp_c_${s}_r$r.log ] && grep -q 'rc=0' logs/xp_c_${s}_r$r.log && continue
  timeout 1200 scripts/vq_lock.sh xp_c_${s}_r$r "bash xpurt/run/camp.sh $s $r"
done; done
rsync -a --exclude '*.out' -e "ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q" arduino@127.0.0.1:/home/arduino/vq/xpurt/run/out/ /scratch/dima/ventuno/xpurt/res/
echo CAMPAIGN_DONE
