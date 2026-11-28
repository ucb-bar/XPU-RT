#!/bin/bash
# mrun.sh NAME: one pass-6 memctn round under the k3_kernopt6 lock, fetch, analyse -> memctn/res/NAME.json (resume-safe)
S=/scratch2/dima/k3_kernopt6; M=$S/memctn; cd $M; n=$1
[ -f res/$n.json ] && { echo "$n done already"; exit 0; }
SSHO="-o BatchMode=yes"
$S/k3lock.sh mc6_$n "bash /root/dima_k3_memctn6/rounds/$n.sh" || { echo "$n FAILED"; cat $S/logs/mc6_$n.log; }
T=/scratch2/dima/k3_mmkopt/modelblaster/harness_k3ir/mm_tools.py
if [[ $n == w_* ]]; then
  mkdir -p board/$n
  rsync -a -e "ssh $SSHO" "root@10.0.3.2:/root/dima_k3_memctn6/out/$n.*" "root@10.0.3.2:/root/dima_k3_memctn6/logs/$n.out" board/$n/
  t=$(echo $n | sed -E 's/^w_([A-Z0-9]+[dr])_f(mc|int|mcold)1_[0-9]+$/w_\2_\1/')
  python3 $T analyze board/$n/$n.0.csv up/tabs/$t.txt --stat board/$n/$n.0 --json res/$n.json > /dev/null && echo "$n analyzed"
else
  rsync -a -e "ssh $SSHO" root@10.0.3.2:/root/dima_k3_memctn6/out/$n board_runs/
  python3 scripts/anarun_ref.py $n --json res/$n.json > /dev/null && echo "$n analyzed"
fi
grep -h "rc=" $S/logs/mc6_$n.log | head -2
