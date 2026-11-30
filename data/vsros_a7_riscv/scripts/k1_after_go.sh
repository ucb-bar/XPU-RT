#!/bin/bash
# wait for the K1 agent's GO_A29A_DONE (bimodal / depth_contended k1a25 builds final), then regenerate the vendor cfgs from
# the final specs and run the paired A7 vendor cells through the arbiter.
cd /scratch2/dima/vsros_sweep/a7_riscv
until grep -q GO_A29A_DONE /scratch2/dima/vsros_sweep/k1/logs/go_a29a.out 2>/dev/null; do sleep 120; done
for c in k1a25_bimodal_full k1a25_depth_contended_full; do grep -q xpurtcp_$c /scratch2/dima/vsros_sweep/k1/bins/$c/xpurtcp_md5.txt || { echo "no build $c"; exit 1; }; done
python3 scripts/mkcfg_k1.py results/a17_k1_selection.json bimodal depth_contended && date -Is > k1a16/cfg/REGEN_AFTER_GO_A29A && md5sum k1a16/cfg/bimodal.cfg k1a16/cfg/depth_contended.cfg >> k1a16/cfg/REGEN_AFTER_GO_A29A
venv/bin/python scripts/a7_arb_k1.py --cells depth_contended,bimodal
echo K1_AFTER_GO_DONE
