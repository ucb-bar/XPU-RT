#!/bin/bash
source /scratch2/dima/k3_mmkopt/scripts/sshopts.sh
# runone.sh NAME : NAME = w_<S><r>_<iso|int><shed>_<run> (walker) or r_<S><r>_<c1|fixed>_<run> (reference);
# round script must exist in board/up/rounds; runs it under the lock, fetches, analyzes into work/res/NAME.json
cd /scratch2/dima/k3_mmkopt
n=$1
[ -f work/res/$n.json ] && { echo "$n done already"; exit 0; }
scripts/sync.sh
scripts/k3lock.sh $n "bash rounds/$n.sh" || { echo "$n FAILED rc"; cat logs/$n.log; }
mkdir -p work/res work/board_runs
if [[ $n == w_* ]]; then
  scripts/fetch.sh $n
  t=$(echo $n | sed -E 's/^w_([A-Z0-9]+[dr])_f?(iso|int)[01]_[0-9]+$/w_\2_\1/')
  python3 modelblaster/harness_k3ir/mm_tools.py analyze work/board/$n/$n.0.csv board/up/tabs/$t.txt --stat work/board/$n/$n.0 --json work/res/$n.json > /dev/null && echo "$n analyzed"
else
  rsync -a -e "ssh $SSHO" root@10.0.3.2:/root/dima_k3_mmkopt/out/$n work/board_runs/
  python3 scripts/anarun_ref.py $n --json work/res/$n.json > /dev/null && echo "$n analyzed"
fi
grep -h "rc=" logs/$n.log | head -2
