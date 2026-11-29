#!/bin/bash
# A12b: A10 HTP-lane proxy placement by in-walker latency (one lane, periodic form), candidate proxy cores
A=/scratch2/dima/vsros_sweep/a9_ventuno; P=/scratch2/dima/k3_rt/venv/bin/python; export PATH=/usr/local/bin:/usr/bin:/bin
SSHO="-o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q"; D=/home/arduino/vq/vsros/a9
N=proxy1; $P $A/scripts/a10_prof.py tables $N yolov8_nano_sc,dronet,yolov8_nano_sf,fastdepth 1 > /dev/null
for d in a10x; do ssh $SSHO arduino@127.0.0.1 "mkdir -p $D/a10x/prof/$N"; rsync -a -e "ssh $SSHO" $A/a10x/ arduino@127.0.0.1:$D/a10x/; done
rsync -a -e "ssh $SSHO" $A/board/ arduino@127.0.0.1:$D/board/
BT=$(sed "s#tables/#$D/a10x/prof/$N/tables/#g" $A/a10x/prof/$N/tables.list)
for c in ${CORES:-3 2 7 6}; do
  /scratch/dima/ventuno/scripts/vq_lock.sh a9_a10px_$c "bash $D/board/a10walk.sh $D/a10x/prof/$N models.txt $BT tr --proxy-cpu 16:$c" > /dev/null
  rsync -a -e "ssh $SSHO" arduino@127.0.0.1:$D/a10x/prof/$N/ $A/a10x/prof/$N/
  echo "proxy $c $($P $A/scripts/a10_prof.py parse $N)"; cp $A/a10x/prof/$N/profile.json $A/a10x/prof/$N/profile_p$c.json
done
