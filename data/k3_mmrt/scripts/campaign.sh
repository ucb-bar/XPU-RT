#!/bin/bash
# campaign.sh: the remaining board work of k3_mmrt, in order, one hold per step (resume-safe: finished runs skip).
# Only after the coordinator says the K3 is back. Walker runs are SCHED_OTHER (mkround default) unless approved.
cd /scratch2/dima/k3_mmrt
scripts/sync.sh
for r in s3 co1 co2; do [ -s logs/$r.log ] && grep -q "rc=0" logs/$r.log && continue; scripts/k3lock.sh $r "bash rounds/$r.sh"; cat logs/$r.log; done
# local: co-run traces -> interference model -> fixed-point (interference-aware) tables
mkdir -p work/co
for s in 1 2; do mkdir -p work/co$s; rsync -a "root@10.0.3.2:/root/dima_k3_mmrt/out/co$s.*" work/co$s/; i=0
  for t in $(tr ',' ' ' < logs/co$s.txt); do cp work/co$s/co$s.$i.csv work/co/$(basename $t .txt).csv; i=$((i+1)); done; done
python3 scripts/interf.py fit work/groups.json work/profile_iso.json board/up/tabs/co work/co --out work/interf_model.json
for sr in Ad Bd C2d Ar Br C2r; do scripts/fixpoint.sh $sr work/interf_model.json
  for r in 1 2 3; do for sh in 0 1; do python3 scripts/mkround.py w_${sr}_int${sh}_$r tabs/w_int_$sr.txt --shed $sh > /dev/null; done; done; done
scripts/sync.sh
# runs, interleaved by repetition so a partial campaign stays balanced
for r in 1 2 3; do for sr in Ad Bd C2d Ar Br C2r; do
  for a in w_${sr}_int1 w_${sr}_int0 w_${sr}_iso1 w_${sr}_iso0 r_${sr}_c1 r_${sr}_fixed; do
    [ -f board/up/rounds/${a}_$r.sh ] && scripts/runone.sh ${a}_$r
  done; done; done
python3 scripts/report.py --md results/board_table.md
