# VENTUNO Q solver Pareto sweep (port of /scratch2/kris/k3fb/runs/k3_fig5)

Same steps as the K3 Figure-5 port (`/scratch2/kris/k3fb/runs/k3_fig5/README.md`), on the Arduino VENTUNO Q (QCS8275):

1. Workloads: Dima's VENTUNO A12 specs (`/scratch2/dima/vsros_sweep/a9_ventuno/specs/<family>.json`, read-only), whose
   networks and periods follow the FireSim wl_sweep families. 9 families (the K3 sweep's 10 minus `legged_vla`: no
   SmolVLA profile in the A12 set) x 5 core configurations x 2 arms (singletons, shard) = 90 workload-arms
   (`data/data/toplevel/ventuno_{singletons,shard}`). Configurations, each with the one NPU lane (htp) of the A12
   setup: full (3 A78C + 4 A55; CPU 7 hosts the NPU proxy and is not offered), quad 2+2, hetero 1+1, ppair (A78C pair),
   epair (A55 pair). The GPU (aocl) is not offered, as in A12.
2. Profiles: Dima's A12 profile tree (`/scratch2/dima/vsros_sweep/a9_ventuno/gen_a12`), copied read-only to `data/gen`
   (neon_a78, neon_a55, mb_htp_v75, mb_aocl_a623; target qcs8275).
3. Solves: `runner.py` (unchanged copy of the K3 runner), the same 14 solvers and budgets (pso / sa 20 s; CP-SAT 60 s,
   4 workers; cpsat:slack / cpsat:robust as in K3 step 2b). Code: XPU-RT ventuno-scenarios 9e212c76
   (`/scratch2/kris/xpu-rt-ventuno`). `dispatch.sh` runs the 1,260 jobs (PAR=8: garden load average was ~85 on 48
   cores at launch, 2026-12-03 12:55; solve times are wall times and are affected by that load).

Numbers are predicted (solver objective), not board runs, as in the K3 and original figures. PRELIMINARY.

4. bimodal rerun (2026-12-03 14:10): the VENTUNO bimodal spec covers a 2,699 ms hyperperiod (K3: 71 ms), ~30,000
   operations per workload, and 100 of its 140 jobs exceeded the 300 s job limit (even the greedy solvers). They were
   rerun with `JOBS=jobs_bimodal.txt JOB_TIMEOUT=1800 bash dispatch.sh` (solver budgets unchanged: CP-SAT 60 s,
   pso / sa 20 s); the longer job limit only covers building and decoding the large workload.

5. Outcome (2026-12-03 19:45): 1,197 of 1,260 solves returned. bimodal cannot enter the every-solver-solved comparison:
   all five CP-SAT variants return no feasible schedule within their 60 s budget on all 10 bimodal cells (~30,000
   operations), and 63 heuristic jobs exceed even the 30-min job limit. `common/` therefore holds the 8 other
   families. `analysis/results.csv` keeps every returned solve.
