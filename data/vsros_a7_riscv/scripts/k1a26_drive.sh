#!/bin/bash
# A7 K1 k1a26 vendor-vs-xpurtcp 5+5, one family at a time as the K1 agent posts <cell> SESSION_DONE in a26_cells.out.
A=/scratch2/dima/vsros_sweep/a7_riscv; L=/scratch2/dima/vsros_sweep/k1/logs
for f in perception_heavy saturation depth_contended bimodal; do
  until grep -q "k1a26_${f}_full SESSION_DONE" $L/a26_cells.out $L/.a26_notified 2>/dev/null; do sleep 60; done
  until [ -x /scratch2/dima/vsros_sweep/k1/bins/k1a26_${f}_full/xpurtcp_k1a26_${f}_full ]; do sleep 60; done
  echo "START $f $(date -Is)"; python3 $A/scripts/a7_arb_k1.py --cells $f --tag a7k1a26
done
echo K1A26_DRIVE_DONE
