# memctn-AOT: ahead-of-time inputs for the memory-contention model

memctn (`xpu-rt/memctn.py`, `xpu-rt/memctn_sched.py`; design in `data/xpurt_memctn/DESIGN.md`) models how much a
dispatch slows down when other dispatches press on the shared L2s and DRAM, and makes the list-scheduling decoder
and the schedule ranking contention-aware. Its parameter files have so far been fitted from walker traces of each
model. memctn-AOT produces the same parameter files before anything of the workload has run:

1. **Once per board** (`scripts/memctn_characterize.py`, `tools/memcontend/memcontend.c`): discover the L2
   topology from sysfs, sweep controlled victims (DRAM / L2 / L1 streaming) against aggressors that read, write or
   copy on the same L2, the other L2 of the same kind and the other kind, plus L2-resident aggressors and polling
   threads, and fit memctn's global constants: `kappa`, per kind `mu_unit` (DRAM victim), `mu_unit_l2` (L2 victim),
   `rho_l2`, `rho`, `lam_l2`, and per source kind `pi_w` (`cross` = 1 fixes the common scale). Output:
   `gen/hw_models/<target>/memctn_hw.json`, keyed by a hash of topology + machines and reused while it matches.
2. **Per workload** (`scripts/memctn_aot_params.py`, `xpu-rt/memctn_traffic.py`): from each dispatch's profiled op
   and shape, predict its real traffic: DRAM reads R (inputs, weights, re-reads of an input that overflows its L2
   share, write-allocate fills), DRAM writes W and L2 operand traffic Q (input swept once per output-channel
   block unless it fits L1). With the measured solo bandwidths these give its DRAM- and L2-bound fractions and
   its sensitivity `mu = mu_unit f_DRAM + mu_unit_l2 f_L2`. The file holds per (model, kind, group)
   `bytes_k`, `bytes_w_k`, `l2_mb_k`, `mu_g`, `pi = 1` and the board's `cpu_cluster` map; `memctn.py` uses those
   fields when present and is unchanged otherwise.
3. **Solve** as before: `XPURT_MEMCTN=<file> python scripts/run_xpurt_schedule.py --networks-json SPEC --solver heft_edf`.
4. **Check** (`scripts/memctn_validate.py`): integrate the model's slowdown over every dispatch's measured interval
   from its real co-runners (and any memcontend aggressors, `aggressors.json`), and compare predicted and measured
   *changes* between a baseline and a contended run, op by op.

## K3 (SpacemiT K3, 2026-11-29)

```bash
python scripts/memctn_characterize.py --spec data/toplevel/networks_k3_mlp1600_dronet480_yolo64_singletons.json
python scripts/memctn_aot_params.py --spec data/toplevel/networks_k3_mlp1600_dronet480_yolo64_singletons_mbmain.json
```

- 412 sweep runs, ~4 min, board locked. Victims run in one process per CPU with interleaved solo runs, because
  A100 DRAM bandwidth changes with physical page placement from process to process (0.10-0.19 ns/B on CPU 8).
  Solo spread after that: <= 1 % X100, 2-13 % A100. Fit: median relative error 11 %, p90 46 % (saturated cases).
- Fitted: `kappa` 26.2 GB/s (DRAM saturation is reached in the sweeps, so the knee is identified); `rho_l2`
  2.2 (X100) / 0.92 (A100); `rho` 0.65 / 0.87; `pi_w` 0.53 / 0.60; `lam_l2` 0.55 / 0.30.
- Controls: threads polling shared flags (the walker's idle workers) +1 % X100, +3 % A100; register-only compute
  next to 15 streaming cores: 0 %.
- A100 threads register in `/proc/set_ai_thread` before they can be pinned to CPUs 8-15; a thread that pins
  itself there cannot create threads pinned to the X100s, so memcontend creates every pinned thread from an
  unpinned main thread. Only `cycles` and `instructions` count on this kernel (no cache-miss events), so traffic
  is predicted and validated through timing.
- Solving the 3-model workload with `heft_edf` and the AOT file gives the same makespan and 0 predicted misses;
  the contention-aware decode takes 326 s against 14 s without it.

Validation on real kernels (dronet-only and yolo-only walker schedules next to memcontend aggressors on the free
cores: same L2, other L2, other kind, L2-resident, write) is in `runs` of the experiment and reported separately.

## Assumptions

- Inputs and weights start in DRAM (producer on another cluster, or evicted since the previous instance); a
  producer on the same L2 makes the prediction an upper bound.
- An op can count on `--l2-share` (default 0.5) of its L2.
- `hardware.memory.oc_tile` output channels per pass over the input (default 16, per kind); per-kernel tiling is
  not modelled.
