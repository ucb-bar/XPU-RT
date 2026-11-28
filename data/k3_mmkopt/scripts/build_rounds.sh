#!/bin/bash
# build_rounds.sh: damped fixed points (<= 3 at a time), then every round script (walker arms, c1, emu)
cd /scratch2/dima/k3_mmkopt
export XPURT_CPSAT_WORKERS=1 OMP_NUM_THREADS=1
SRS="Ad Bd C2d Ar Br C2r"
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
