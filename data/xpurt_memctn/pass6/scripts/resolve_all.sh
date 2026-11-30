#!/bin/bash
# resolve_all.sh: pass-6 profiles -> gen_iso; W-mc (heft_edf + XPURT_MEMCTN, re-timed nominal, table) and
# W-int (iso solve, damped fixed point, table) for the six specs. At most 3 solver processes at a time.
set -e
M=/scratch2/dima/k3_kernopt6/memctn; cd $M
K=/scratch2/dima/k3_mmkopt; T=$K/modelblaster/harness_k3ir/mm_tools.py; N=loco=loco,viplanner=vipl,clipseg=clip,da2_depth_2hz=da2,smolvla=svla
P=$M/work/profile_iso.json; MCM=/scratch2/dima/xpurt_memctn/work/mcm_params.json
export XPURT_CPSAT_WORKERS=1 OMP_NUM_THREADS=1
rm -rf work/gen_iso; python3 $T gen $P --nodes $N --out work/gen_iso
SRS="Ad Bd C2d Ar Br C2r"
for sr in $SRS; do ( XPURT_MEMCTN=$MCM scripts/solve_mc.sh work/gen_iso $K/work/specs/g_$sr.json work/sched/mc2_$sr.json > logs/solve_mc2_$sr.txt 2>&1
   scripts/solve_int.sh work/gen_iso $K/work/specs/g_$sr.json work/sched/iso_$sr.json > logs/solve_iso_$sr.txt 2>&1 ) &
  while [ $(jobs -r | wc -l) -ge 3 ]; do sleep 2; done; done; wait
for sr in $SRS; do
  python3 /scratch2/dima/xpurt_memctn/XPU-RT/scripts/memctn_retime.py work/sched/mc2_$sr.json $K/work/specs/g_$sr.json $MCM $P --out work/sched/mc2rt_$sr.json > logs/retime_mc2_$sr.txt
  python3 $T table work/sched/mc2rt_$sr.json $K/work/specs/g_$sr.json $K/work/groups.json --nodes $N --out up/tabs/w_mc_$sr.txt --epochs 32 --warm 2
done
echo MC_DONE
for sr in $SRS; do scripts/fixpoint.sh $sr > logs/fix_$sr.txt 2>&1 &
  while [ $(jobs -r | wc -l) -ge 3 ]; do sleep 5; done; done; wait
echo RESOLVE_DONE
