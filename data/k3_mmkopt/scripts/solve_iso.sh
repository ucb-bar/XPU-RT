#!/bin/bash
cd /scratch2/dima/k3_mmkopt
T=modelblaster/harness_k3ir/mm_tools.py; N=loco=loco,viplanner=vipl,clipseg=clip,da2_depth_2hz=da2,smolvla=svla
export XPURT_CPSAT_WORKERS=1 OMP_NUM_THREADS=1
rm -rf work/gen_iso work/gen_node; python3 $T gen work/profile_iso.json --nodes $N --out work/gen_iso
python3 scripts/mk_nodegen.py work/profile_iso.json work/gen_node
for sr in Ad Bd C2d Ar Br C2r; do ( scripts/solve.sh work/gen_iso work/specs/g_$sr.json work/sched/iso_$sr.json > logs/solve_iso_$sr.txt 2>&1;
  scripts/solve.sh work/gen_node work/specs/g_$sr.json work/sched/node_$sr.json > logs/solve_node_$sr.txt 2>&1 ) &
  while [ $(jobs -r | wc -l) -ge 3 ]; do sleep 5; done; done; wait
for sr in Ad Bd C2d Ar Br C2r; do python3 $T table work/sched/iso_$sr.json work/specs/g_$sr.json work/groups.json --nodes $N --out board/up/tabs/w_iso_$sr.txt --epochs 32 --warm 2; done
echo ISO_DONE
