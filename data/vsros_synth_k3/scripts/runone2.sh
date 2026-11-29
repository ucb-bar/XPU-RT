#!/bin/bash
# runone.sh NAME : NAME = r_<fam>_<ros|xpurt>_<block>; one locked board hold, then fetch into work/board/NAME/
source /scratch2/dima/vsros_sweep/k3_synth/scripts/sshopts.sh
K=/scratch2/dima/vsros_sweep/k3_synth; cd $K
n=$1; fam=$(echo $n | sed -E 's/^r_(legged_[a-z]+)_(ros|xpurt)_[0-9]+[a-z]?$/\1/'); arm=$(echo $n | sed -E 's/^r_legged_[a-z]+_(ros|xpurt)_.*/\1/')
[ -f work/board/$n/DONE ] && { echo "$n done already"; exit 0; }
if [ $arm = ros ]; then cmd="bash run_ros.sh $fam $n"; else cmd="bash run_x.sh $fam $n"; fi
scripts/k3lockq.sh $n "$cmd"; rc=$?
mkdir -p work/board/$n
if [ $arm = ros ]; then
  rsync -a -e "ssh $SSHO" --exclude roslog root@10.0.3.2:/root/dima_k3_vsros_synth/out/$n/ work/board/$n/
else
  rsync -a -e "ssh $SSHO" "root@10.0.3.2:/root/dima_k3_vsros_synth/out/$n.*" root@10.0.3.2:/root/dima_k3_vsros_synth/logs/$n.out work/board/$n/
fi
cp logs/$n.log work/board/$n/hold.log
[ $rc = 0 ] && touch work/board/$n/DONE
echo "$n rc=$rc"; exit $rc
