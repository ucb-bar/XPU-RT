#!/bin/bash
# A12 periodic profiles for the A9 walker (proxy hart 16 on CPU 2, fallback ops inline there; solver cores B 0,1,3 / L 4-7)
A=/scratch2/dima/vsros_sweep/a9_ventuno; P=/scratch2/dima/k3_rt/venv/bin/python
export PATH=/usr/local/bin:/usr/bin:/bin VQ_A9=1 VQ_A9_CORES="${CORES_OVR:-B=0,1,3;L=4,5,6,7}"
SSHO="-o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q"; D=/home/arduino/vq/vsros/a9
run() {  # BATCH NETS WIDTHS
  $P $A/scripts/prof_periodic.py tables $1 $2 $3 > /dev/null || return
  ssh $SSHO arduino@127.0.0.1 "mkdir -p $D/profile/periodic/$1"; rsync -a -e "ssh $SSHO" $A/profile/periodic/$1/ arduino@127.0.0.1:$D/profile/periodic/$1/
  BT=$(sed "s#tables/#$D/profile/periodic/$1/tables/#g" $A/profile/periodic/$1/tables.list)
  /scratch/dima/ventuno/scripts/vq_lock.sh a9_pp_$1 "WALKER=${WK:-k3ir_a12} HTPDIR=${HD:-htp} PROXY=16:2 bash $D/board/walkq.sh $D/profile/periodic/$1 models.txt $BT tr"
  rsync -a -e "ssh $SSHO" arduino@127.0.0.1:$D/profile/periodic/$1/ $A/profile/periodic/$1/
  cp /scratch/dima/ventuno/logs/a9_pp_$1.log $A/profile/periodic/$1/; grep -E "rc=|rror" $A/profile/periodic/$1/a9_pp_$1.log | head -3
  $P $A/scripts/prof_periodic.py parse $1
}
run $BATCHES
echo PP_DONE
