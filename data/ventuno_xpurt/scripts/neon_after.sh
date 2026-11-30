#!/bin/bash
cd /scratch/dima/ventuno
until grep -q CAMPAIGN2_DONE xpurt/campaign2.log; do sleep 10; done
timeout 1500 scripts/vq_lock.sh xp_neon1 "bash xpurt/run/neon1.sh"
rsync -a --exclude '*.out' -e "ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q" arduino@127.0.0.1:/home/arduino/vq/xpurt/run/out/ /scratch/dima/ventuno/xpurt/res/
rsync -a -e "ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q" arduino@127.0.0.1:/home/arduino/vq/xpurt/run/groups_neon.json arduino@127.0.0.1:/home/arduino/vq/xpurt/run/profn /scratch/dima/ventuno/xpurt/board/
echo NEON1_DONE
