#!/bin/bash
cd /scratch/dima/ventuno
until grep -q CAMPAIGN3_DONE xpurt/campaign3.log; do sleep 10; done
scripts/vq_lock.sh xp_c4 "for r in 0 1 2; do bash xpurt/run/camp4.sh \$r; done"
rsync -a --exclude '*.out' -e "ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q" arduino@127.0.0.1:/home/arduino/vq/xpurt/run/out/ /scratch/dima/ventuno/xpurt/res/
echo CAMPAIGN4_DONE
