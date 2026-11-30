# fid_sched: XPU-RT fidelity walker on Zephyr (Saturn + Gemmini FireSim SoC)

Walks a mode table from `xpu-rt/fidelity_export.py` (header `ft_table.h`, made by `scripts/fid_sched_gen.py`) on
hart 0 under three policies (overrun / shed / truncate) on the same co-runner burst trace. Real tasks: GateNet
c3/c6/c9/c12 160x128 (ModelBlaster gemmini_rvv, per-layer dispatch tables), heatmap decode, MPC6 ADMM with a
per-iteration anytime hook (`src/ctrl.c`, `mpc_iter_continue`). est/planner are calibrated spins.

Not in git (large, regenerable): `gen/det_c{3,6,9,12}/` = the ModelBlaster generated sources of the width variants
(`/scratch/dima/fidelity_sched/mb/examples/fs_c*_160x128/int8/generated/gemmini_rvv`, fs_c12_160 for c12) with
`pc_max_cs`/`PC_MAX_CS` renamed to `det_cN`/`DET_CN` and `#define mb_rq_stack det_cN_mb_rq_stack` prepended to
kernels.c; `src/fid_data.c` (one GateNet output frame + the MPC6 input stream from the
closed-loop study's minimal/cbench/bench_data.c). Working copy: /scratch/dima/fidelity_sched/zephyr/fid_sched.

    python3 scripts/fid_sched_gen.py --out <gen>/pt_b10 --f-mhz 60 --nhp 60 --burst-hz 10 --burst-ms 6
    ./build.sh <gen>/pt_b10 <build>            # BlasterMerge zephyr-chipyard-sw env, board rocketchip_virt_riscv64
    python3 scripts/fid_sched_compare.py <gen>/pt_b10 <uartlog>
