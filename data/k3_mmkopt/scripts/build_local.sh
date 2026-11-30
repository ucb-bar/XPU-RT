#!/bin/bash
# build_local.sh: after phase 1 -- profiles, interference model, iso / damped-int / node-level solves, all tables
# and round scripts (walker arms, c1, emu). At most 3 solver processes at a time.
set -e
cd /scratch2/dima/k3_mmkopt
T=modelblaster/harness_k3ir/mm_tools.py; N=loco=loco,viplanner=vipl,clipseg=clip,da2_depth_2hz=da2,smolvla=svla
export XPURT_CPSAT_WORKERS=1 OMP_NUM_THREADS=1
python3 $T profparse work/groups.json board/up/tabs/prof work/s2 --out work/profile_iso.json > logs/profparse.txt
rm -rf work/gen_iso work/gen_node; python3 $T gen work/profile_iso.json --nodes $N --out work/gen_iso
python3 scripts/mk_nodegen.py work/profile_iso.json work/gen_node
python3 scripts/interf.py fit work/groups.json work/profile_iso.json board/up/tabs/co work/co --out work/interf_model.json > logs/interf_fit.txt
SRS="Ad Bd C2d Ar Br C2r"
for sr in $SRS; do ( scripts/solve.sh work/gen_iso work/specs/g_$sr.json work/sched/iso_$sr.json > logs/solve_iso_$sr.txt;
  scripts/solve.sh work/gen_node work/specs/g_$sr.json work/sched/node_$sr.json > logs/solve_node_$sr.txt ) &
  while [ $(jobs -r | wc -l) -ge 3 ]; do sleep 5; done; done; wait
for sr in $SRS; do python3 $T table work/sched/iso_$sr.json work/specs/g_$sr.json work/groups.json --nodes $N --out board/up/tabs/w_iso_$sr.txt --epochs 32 --warm 2; done
for sr in $SRS; do scripts/fixpoint.sh $sr work/interf_model.json > logs/fix_$sr.txt 2>&1 &
  while [ $(jobs -r | wc -l) -ge 3 ]; do sleep 5; done; done; wait
for sr in $SRS; do for r in 1 2 3; do
  for sh in 0 1; do python3 scripts/mkround.py w_${sr}_int${sh}_$r tabs/w_int_$sr.txt --shed $sh > /dev/null
    python3 scripts/mkround.py w_${sr}_fint${sh}_$r tabs/w_int_$sr.txt --shed $sh --fifo 20 > /dev/null; done
  python3 scripts/mkround.py w_${sr}_iso1_$r tabs/w_iso_$sr.txt --shed 1 > /dev/null
  python3 scripts/mkround.py w_${sr}_fiso1_$r tabs/w_iso_$sr.txt --shed 1 --fifo 20 > /dev/null
done; done
S=/scratch2/dima/k3_stacks/results/specs
for r in 1 2 3; do
  for st in A B; do python3 scripts/mkruns_ref.py $st c1 $r $S/stack_$st.json x d; python3 scripts/mkruns_ref.py $st c1 $r work/specs/g_${st}r.json x r; done
  for st in A B C2; do for t in d r; do python3 scripts/mkruns_ref.py $st fixed $r work/specs/g_$st$t.json work/sched/node_$st$t.json $t; done; done
done
echo BUILD_DONE
