#!/bin/bash
source /scratch2/dima/xpurt_memctn/scripts/sshopts.sh
# runone.sh NAME: run board/up/rounds/NAME.sh under the lock, fetch, analyse into work/res/NAME.json
cd /scratch2/dima/xpurt_memctn
n=$1
[ -f work/res/$n.json ] && { echo "$n done already"; exit 0; }
scripts/k3lock.sh $n "bash rounds/$n.sh" || { echo "$n FAILED rc"; cat logs/$n.log; }
T=/scratch2/dima/k3_mmkopt/modelblaster/harness_k3ir/mm_tools.py
if [[ $n == w_* ]]; then
  mkdir -p work/board/$n
  rsync -a -e "ssh $SSHO" "$K3:/root/dima_k3_memctn/out/$n.*" "$K3:/root/dima_k3_memctn/logs/$n.out" work/board/$n/
  t=$(echo $n | sed -E 's/^w_([A-Z0-9]+[dr])_f(mc|int)1_[0-9]+$/w_\2_\1/')
  python3 $T analyze work/board/$n/$n.0.csv board/up/tabs/$t.txt --stat work/board/$n/$n.0 --json work/res/$n.json > /dev/null && echo "$n analyzed"
else
  rsync -a -e "ssh $SSHO" $K3:/root/dima_k3_memctn/out/$n work/board_runs/
  python3 scripts/anarun_ref.py $n --json work/res/$n.json > /dev/null && echo "$n analyzed"
fi
grep -h "rc=" logs/$n.log | head -2
