#!/bin/bash
cd /scratch/dima/ventuno
scripts/vq_lock.sh xp_fifo2 "bash xpurt/run/fifo.sh"
for r in 0 1 2; do scripts/vq_lock.sh xp_c3_r$r "bash xpurt/run/camp3.sh $r"; done
rsync -a --exclude '*.out' -e "ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q" arduino@127.0.0.1:/home/arduino/vq/xpurt/run/out/ /scratch/dima/ventuno/xpurt/res/
echo CAMPAIGN3_DONE
