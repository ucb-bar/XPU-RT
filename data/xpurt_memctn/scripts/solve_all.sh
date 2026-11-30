#!/bin/bash
# solve_all.sh TAG [env...]: contention-aware solves of the six group specs (3 at a time) -> work/sched/TAG_SR.json
cd /scratch2/dima/xpurt_memctn
TAG=$1; shift
K=/scratch2/dima/k3_mmkopt/work
for sr in Ad Bd C2d Ar Br C2r; do
  ( env "$@" XPURT_MEMCTN=${MCM:-$PWD/work/mcm_params.json} scripts/solve.sh $K/gen_iso $K/specs/g_$sr.json work/sched/${TAG}_$sr.json > logs/solve_${TAG}_$sr.txt 2>&1 ) &
  while [ $(jobs -r | wc -l) -ge 3 ]; do sleep 2; done
done; wait
echo SOLVED $TAG
