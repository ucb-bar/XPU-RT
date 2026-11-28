#!/bin/bash
# phase 1 (k3_mmkopt): --check holds, group profiles (s2), co-run pairs (co1, co2); then fetch
cd /scratch2/dima/k3_mmkopt
scripts/sync.sh
for r in v2 v3 s2 co1 co2; do
  [ -s logs/$r.log ] && grep -q "rc=0" logs/$r.log && [ "$r" != v2 -a "$r" != v3 ] && continue
  scripts/k3lock.sh $r "bash rounds/$r.sh"; cat logs/$r.log
done
source scripts/sshopts.sh
mkdir -p work/s2 work/co
rsync -a -e "ssh $SSHO" "root@10.0.3.2:/root/dima_k3_mmkopt/out/s2.*" work/s2/
i=0; for t in $(grep -o "tabs/prof/[^ ]*" board/up/rounds/s2.sh | tr "," " "); do cp work/s2/s2.$i.csv work/s2/$(basename $t .txt).csv; i=$((i+1)); done
for s in 1 2; do mkdir -p work/co$s; rsync -a -e "ssh $SSHO" "root@10.0.3.2:/root/dima_k3_mmkopt/out/co$s.*" work/co$s/; i=0
  for t in $(tr ',' ' ' < logs/co$s.txt); do cp work/co$s/co$s.$i.csv work/co/$(basename $t .txt).csv; i=$((i+1)); done; done
echo PHASE1_DONE
