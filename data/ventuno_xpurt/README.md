# ventuno_xpurt: XPU-RT schedulers and the multi-model walker on the Arduino VENTUNO Q (QCS8275, HTP v75)

2026-11-28. Runtime: ModelBlaster branch `ventuno-xpurt` (harness_k3ir: `k3ir mm --platform vq`, `src/xk_qnn.c`,
`vq_tools.py`), built natively on the board (`make ventuno`). Scheduler: this branch (`ventuno-xpurt`, off
xpurt-memctn6), with memctn kinds / machine map from the parameter file and `XPURT_UNSUPPORTED_PENALTY_MS`.
Write-up: /scratch/dima/ventuno/REPORT.md section 12. Board work dir /home/arduino/vq/xpurt; garden work dir
/scratch/dima/ventuno/xpurt (segment contexts, traces).

- `RATES.md` - stacks, rates and arms, written before any stack run.
- `board/` - model lines (`models_vq.txt`, `models_eq.txt` = student at QNN priority 100), groups, every walker
  table that ran (`stk/`: wper, wiso, wmc, wprio, c1; `prof*/`: isolated profiles; `co/`: GPU-HTP co-runs;
  `t0/`: smoke / numerics), board scripts (`vqmm.sh`, `camp.sh`, `camp2.sh`).
- `profiles/` - group profiles (back-to-back `prof_iso`, periodic `prof_per`, memctn-inflated `prof_mcinfl`), the
  VENTUNO memctn parameters `mcm_vq.json`.
- `gen_*` - the XPU-RT profile trees (hw qnn_htp_v75 / qnn_gpu_a623 / ref_a78 / ref_a55; sentinel rows where a
  kind has no implementation).
- `specs/`, `sched/` - group-level specs (A/B/C2 at the K3 rates `_d`, at VENTUNO rates `_x`) and the solved
  schedules with logs (`per_` / `iso_` auto, `cps*_` CP-SAT, `mc_` memctn decode, `cpsmc_` CP-SAT on the
  memctn-inflated profile).
- `scripts/`, `tools/` - solve, campaign, sync, ONNX splitter, numerics check, report.
- `results/` - board_table.md, pred_error.md, runs.json (copied after the campaign).
