# Memory-contention models for static-table scheduling: a survey for XPU-RT

Scope. XPU-RT builds an offline table of op-group dispatches (10-25 ms each) on gangs of
1/2/4/8 same-kind cores of the SpacemiT K3 (2x4 X100 in two 4 MB L2 clusters, 2x4 A100 in two
1 MB L2 clusters, one LPDDR channel, no L3). It solves the table with list schedulers (HEFT,
deadline-aware HEFT, an insertion SSGS decoder) or CP-SAT, and a run-time walker executes it.
The measured co-run slowdowns are large and mostly cross-kind (X100 victim with A100 aggressors
+40-87 %, A100 victim with X100 aggressors +10-27 %, same kind on the other cluster +7-22 %),
while the average DRAM traffic is low (~6.5 of ~22 GB/s). The current model is rank-1
(victim sensitivity x aggressor pressure), linear in aggressor width, and applied through a
solve/inflate/re-solve fixed point that oscillates.

For each family below we note what it models, its inputs, the cost to compute it, and how it
fits XPU-RT: the inner-loop cost in a list scheduler (**LS**), whether it can be encoded in
CP-SAT (**CP**), and whether the walker can enforce it at run time (**RT**). All citations were
checked against a publisher, DBLP or author page; the identifiers are in the reference list.

---

## 1. Memory-bandwidth regulation (run-time enforcement)

- **MemGuard** [1, 2]: an OS mechanism that gives each core a bandwidth budget per regulation
  period, counts LLC misses with PMU overflow interrupts, and throttles the core once its budget
  is spent. Unused reserved bandwidth is reclaimed, and a best-effort share is spread on top.
  Its inputs are a per-core budget and a guaranteed total (the "guaranteed" bandwidth is a
  measured worst case, well below the peak). The cost is a PMU interrupt per period plus one at
  each overflow. **Fit:** it turns contention into a *capacity* that the planner can reason
  about. Each dispatch's cost becomes its runtime at the guaranteed environment, so there is no
  fixed point. LS: O(1) per check. CP: one `cumulative` over bandwidth demand. RT: needs usable
  PMU miss counters with overflow interrupts on the X100 and A100.
- **BWLOCK / BWLOCK++** [3]: throttles the *other* cores only while a declared memory-critical
  section runs (BWLOCK++ protects GPU kernels from CPU co-runners). It matches XPU-RT's
  "protect the deadline-critical dispatch" case: the walker could raise a lock around the 50 Hz
  locomotion policy.
- **Refinements.** Per-bank and parallelism-aware variants follow from the finding that
  regulating raw bandwidth does not isolate when contention sits in MSHRs or write-back buffers
  [16, 17]. Saeed et al. [5] regulate on DRAM *utilisation* rather than bandwidth (up to 4x more
  best-effort throughput than static regulation). Sullivan et al. [6] regulate per LLC bank.
  **MemPol** [4] polls counters from outside the cores at microsecond scale and throttles
  through debug halts instead of interrupts. Microsecond granularity matters when the
  contention is bursty.
- **Hardware regulators.** BRU [7] is a cycle-granularity hardware regulator placed between the
  private caches and shared memory. It throttles misses and write-backs and supports core
  domains (an open RISC-V design). Arm **MPAM** [8] provides partition IDs on requests, cache
  portion control, min/max/proportional memory-bandwidth controls and bandwidth monitors.
  Intel **RDT** [9] provides CAT (LLC ways) and MBA (approximate per-core throttling), and
  Sohal et al. [10] found the MBA/MBM interfaces "unclear and incomplete" for real-time use.
  For RISC-V, **Ssqosid + CBQRI** (ratified v1.0, 2024) [11] define per-hart RCID/MCID tags and
  a capacity/bandwidth controller register interface. Whether the K3 implements Ssqosid/CBQRI,
  or any QoS knob between the X100 and A100 clusters, is not established. That is the first
  thing to check.
- **Accelerator plus CPU** [12]: profile-driven regulation that combines CPU throttling with Arm
  QoS traffic shaping for accelerators. The authors report about 6 % average runtime
  over-prediction, provided DRAM stays below saturation. This is the closest analogue to
  regulating an "AI-core" cluster against CPU clusters.

## 2. Phased / predictable execution (PREM family)

- **PREM** [13]: the compiler splits tasks into memory phases (prefetch into the local cache)
  and compute phases (no main-memory traffic). The scheduler serialises memory phases so that
  at most one core uses DRAM at a time. **3-phase / AER** [14] generalises this to
  acquisition, execution and restitution phases, with bus interference modelled during the
  first and third phases. **Memory-centric scheduling** [15] adds a coarse-grained TDMA memory
  schedule across cores.
- **Static tables.** Becker et al. [18] build an ILP-optimal *time-triggered* schedule with
  private banks and dedicated access phases (with a heuristic within 0.5 % of optimal).
  Matějka et al. [19] combine PREM compilation with ILP static scheduling on a Tegra X1 and
  report variance reduced about 9x at similar average performance. **HePREM** [20] applies PREM
  to integrated GPUs and reports near-zero timing variability at a 59 % performance loss for
  50/50 bandwidth sharing.
- **Fit.** The model is "a dispatch is a sequence of memory-heavy and compute-heavy intervals"
  with mutual exclusion or TDMA on the memory intervals. Inputs are per-phase durations and
  footprints. CP: memory phases become sub-intervals under `NoOverlap` or `cumulative` (exact
  and cheap). LS: O(1). RT: the walker's time-triggered releases already provide the alignment.
  The problem is that DNN op groups are not PREM-compliant. Weights and activations of
  10-25 ms groups do not fit a 1-4 MB L2, so a "compute phase" still streams memory. A
  realistic adaptation is coarse *phase tagging* of op groups (e.g. memory-bound attention or
  upsampling groups vs compute-bound GEMM groups), with tagged-heavy groups kept from
  overlapping across kinds. The unused 3 MB TCM plus the AI DMA engine are the natural PREM
  "local memory + prefetch" path for the A100s.

## 3. Interference-aware response-time analysis

- **Analytical DRAM models.** Kim et al. [21] model banks, the bus and FR-FCFS re-ordering to
  bound the delay per request. The bound is close to the measured worst case on their
  platform. Yun et al. [22] extend this to OoO cores with multiple outstanding requests and
  read/write buffers, and show that the earlier one-request assumption underestimates delay
  (by up to 62 % in their tests). Dasari et al. [23] bound bus requests per task for
  response-time analysis. Hassan and Pellizzoni [24] formulate contention on heterogeneous COTS
  MPSoCs as an ILP over request counts, priorities and controller policy (open source).
- **MRTA** [25]: a compositional framework that derives response times from per-task resource
  *demand* (memory accesses), not from context-independent WCETs, with swappable bus
  arbitration (RR, FIFO, FP, TDMA) and DRAM refresh.
- **Pessimism.** The bounds assume the worst arrival of every competing request, so they are
  safe but loose when the actual co-runners are known. Carletti et al. [26] show that the
  *worst* interference pattern depends on the platform: on one SoC it was more than 9x worse
  than the usual read-only aggressor. Calibrating with read-only bandwidth hogs therefore
  *under*-estimates.
- **Fit.** Inputs are per-dispatch request counts and controller and arbiter parameters. The
  K3 LPDDR controller and interconnect policies are undocumented here, so the platform
  parameters are not available. The structural idea transfers directly: *delay = f(own demand,
  co-runner demand)*, computed per overlap window, iterated monotonically to a fixed point (RTA
  iterates from below and only increases, so it converges; XPU-RT's re-solve oscillates
  because the overlaps themselves change). Skalistis and Kritikakou [27] adapt
  *time-triggered* schedules at run time using interference-sensitive WCETs without timing
  anomalies. This is the closest published match to the XPU-RT walker.

## 4. Cache and bank partitioning / colouring

- **PALLOC** [28]: a bank-aware Linux buddy allocator that gives cores private DRAM banks. It
  removes inter-core bank conflicts but leaves the bus bottleneck, and the authors suggest
  pairing it with MemGuard. **Coloured lockdown** [29] combines page colouring with cache-way
  locking for hot pages. **Jailhouse colouring** [30] provides hypervisor-level cache and bank
  colouring that is transparent to the OS and DMA-friendly, and the authors note that
  colouring is harder to implement on newer SoCs. **MSHR / write-back buffer** results
  [16, 17] show that partitioning alone fails on non-blocking caches (up to 300x slowdown from
  write-back buffer DoS even with a partitioned LLC).
- **Fit.** These mechanisms reduce the *coefficients* of a contention model; they are not a
  scheduling model. The K3 has no shared L3, so cache colouring is moot across clusters. Bank
  colouring needs the LPDDR address-to-bank mapping (unknown) and conflicts with huge pages and
  large DNN tensors. Low priority for XPU-RT, except as an experiment to test whether
  row-buffer and bank conflicts explain the slowdown at low average bandwidth.

## 5. Slowdown-prediction models (architecture / systems)

- **Bubble-Up** [31]: a tunable synthetic "bubble" probes each application's *sensitivity
  curve* (slowdown vs bubble size) and its *pressure* (equivalent bubble size). The predicted
  co-run slowdown is the sensitivity at the partner's pressure, within 1-2 % in the authors'
  report. This is exactly XPU-RT's rank-1 structure, but with a **non-linear sensitivity curve**
  in place of a linear coefficient. It costs one sweep per victim and one pressure measurement
  per aggressor. LS: a table lookup. CP: piecewise-linear via `element` or `AddAllowedAssignments`
  on a discretised pressure level.
- **Paragon / Quasar** [32]: classify interference sensitivity and caused interference against
  a set of microbenchmarks ("sources of interference"), using collaborative filtering from
  sparse profiling. This is useful if the number of op groups grows: profile a few co-runs
  each and infer the rest.
- **STFM / MISE / ASM** [33, 34, 35]: hardware-oriented slowdown estimators. MISE estimates
  slowdown from the ratio of a program's memory-request service rate alone vs shared
  (8.8 % average error in a 4-core evaluation). ASM extends this to shared-cache plus memory
  interference. Both need memory-controller support (prioritisation epochs), so they do not run
  on the K3. The modelling lesson is that **slowdown is proportional to the loss of memory
  service rate**, not to the aggressor's average bandwidth.
- **Dirigent** [36]: a fine-time-scale run-time controller that predicts a latency-critical
  task's progress and adjusts co-runner resources (frequency, cache) to hit its deadline
  without overprovisioning. It is a model for the walker's "shed or slow doomed jobs" logic.
- **PCCS** [37]: a processor-centric, **three-region piecewise** slowdown model for
  heterogeneous SoCs (CPU, GPU, DLA). The victim's slowdown is a function of its own requested
  memory throughput and the external traffic, with the parameters calibrated by controllable
  traffic generators ("calibrators"). Reported average error fell to 3.7 % (CPU), 8.7 % (GPU)
  and 5.6 % (DLA) from 13.4/30.3/20.6 % with the prior model. It is the most directly
  applicable model here: per processor kind, a handful of parameters, calibrated once.
- **Gables** [38]: a roofline per IP block plus a shared-DRAM bandwidth equation, intended
  for early design. It is useful as a sanity bound (it predicts no slowdown while the summed
  demand is below the DRAM roof, so XPU-RT's slowdowns at ~30 % average utilisation are a
  sign of burst, latency or arbitration effects, not of roofline saturation).

## 6. Interference-aware DNN co-location and placement

- **HaX-CoNN** [39]: per-layer profiles on each accelerator (Orin, Xavier GPU+DLA, Snapdragon
  865) plus a **PCCS-based contention model**, with layer-to-accelerator mapping and transitions
  solved by **Z3** (an SMT solver). It reports up to 45 % lower contention and up to 32 % lower
  latency / 29 % higher throughput than greedy schedulers. D-HaX-CoNN re-solves at run time.
  It is the closest prior work to XPU-RT's CP-SAT path. It shows that a piecewise slowdown can
  be encoded as solver constraints over layer-group overlaps. **AxoNN** [40] is the earlier
  Z3-based layer mapping under an energy target on Xavier GPU+DLA.
- **Mobile multi-DNN runtimes.** **Band** [41] partitions DNNs into subgraphs and schedules
  them across heterogeneous mobile processors dynamically (latency SLOs, fallback ops).
  **CoDL** [42] co-executes operators on CPU and GPU with a *concurrency-aware* latency
  predictor. **OmniBoost** [43] maps multiple DNNs on HiKey970 using learned embeddings plus
  search. These are online heuristics with contention handled implicitly in the profiles.
- **Multi-tenant NPUs.** **PREMA** [44] provides a preemptive NPU with predicted job sizes and
  token scheduling. **AI-MT** [45] pairs compute-heavy and memory-heavy sub-layers from
  different networks, so co-scheduling is chosen to *balance* bandwidth. **Planaria** [46]
  provides spatial fission of a systolic array. **Herald** [47] co-designs heterogeneous
  dataflow sub-accelerators and a layer scheduler. **MAGMA** [48] uses a genetic algorithm for
  multi-DNN, multi-sub-accelerator mapping. These assume accelerator-internal models and
  bandwidth shares rather than measured COTS contention. The AI-MT idea (pair memory-bound with
  compute-bound work) is a heuristic XPU-RT can use as a tie-breaker.
- **CPU-iGPU characterisation** [49]: on commercial SoCs, CPU cores and an integrated GPU
  inflate each other's latency asymmetrically. This motivates memory-centric scheduling and
  matches XPU-RT's cross-kind asymmetry.
- Jetson "Jedi" (GPU+DLA pipelining) is cited by later reviews, but its primary record could
  not be located, so it is omitted.

## 7. Scheduling with resource-dependent durations (OR / CP)

- **RCPSP with cumulative resources** [50, 51]: renewable resources with capacity, where each
  activity has a fixed demand. *Multi-mode* RCPSP gives each activity several (duration,
  demand) modes, which is the natural encoding of "gang width x contention level". The
  *flexible resource profile* RCPSP (FRCPSP) [52] lets demand vary per period, and the
  variable-intensity MIP model performed best in that study.
- **Resource-dependent processing times** [53]: unrelated machines where the processing time
  depends on the amount of a shared discrete resource assigned. The authors give a
  4-approximation (3.75 after tuning) via LP plus list scheduling. This is the theory behind
  "a job's time depends on the bandwidth share it receives".
- **CP encodings.** CP Optimizer [50] has intervals, `cumul` functions, `pulse` and
  `stepAt` terms, and state functions. CP-SAT [54] has optional intervals, `NoOverlap`,
  `Cumulative` (fixed or variable demands), `Reservoir`, `Element` and table constraints, and
  multiplication equality. The usual patterns are:
  1. **Capacity form**: each dispatch gets a bandwidth or "pressure" demand, a `Cumulative`
     constraint caps the total per window, and the duration is the value at the cap. This is
     exact, linear and cheap.
  2. **Mode form**: optional intervals per (width, contention level), with the level tied to
     the set of overlapping kinds through Boolean overlap literals and `Element` lookups into a
     calibrated table. This is exact for a small number of kinds (four clusters here), but the
     overlap literals grow quadratically.
  3. **Time-bucket form** (FRCPSP-style): durations are integrated over discrete buckets with
     per-bucket slowdown. This is the most faithful option and the most expensive to solve.
- **Fit.** Speed scaling and time-varying capacity fit form 3 directly. Forms 1 and 2 avoid the
  outer fixed point entirely, because contention is decided inside one solve.

---

## Summary table

| Approach | Models | Inputs | Compute cost | LS inner loop | CP-SAT encoding | Walker enforcement |
|---|---|---|---|---|---|---|
| MemGuard / BWLOCK [1-3] | per-core bandwidth budget | budget, guaranteed BW | PMU IRQ per period | O(1) cap check | `Cumulative` on BW demand | PMU throttle (need K3 counters) |
| MemPol / BRU / per-bank [4-7] | fine-grained (µs / cycle) regulation | budgets, domains | low (hw / poller) | O(1) | same | needs hw or debug unit |
| MPAM / RDT / CBQRI [8-11] | hw partition + BW limits | partition IDs, % limits | none | O(1) | same | hw (K3 support unknown) |
| PREM / AER / memory-centric [13-15, 18-20] | exclusive or TDMA memory phases | phase split, footprints | compiler + ILP | O(1) | `NoOverlap` / `Cumulative` on phases | time-triggered release (have) |
| Analytical RTA [21-25] | worst-case per-request delay | request counts, DRAM/arbiter params | per-task fixed point | O(k) per window | hard (bounds are iterative) | none (offline only) |
| Bank/cache colouring [28-30] | removes bank/set conflicts | address map | allocator change | n/a | n/a | allocator (address map unknown) |
| Bubble-Up / Paragon [31, 32] | sensitivity curve x pressure | sweeps vs bubble | 1 sweep / op group | table lookup | `Element` on discretised level | none |
| MISE / ASM / STFM [33-35] | slowdown = service-rate loss | MC hardware support | hw | n/a | n/a | needs MC hw |
| PCCS [37] | 3-region piecewise slowdown per kind | calibrator sweeps | few params / kind | O(k) | piecewise via `Element` / modes | none (model) |
| Gables [38] | per-IP roofline + shared BW | peak perf, BW, intensity | closed form | O(1) | linear | none |
| HaX-CoNN / AxoNN [39, 40] | per-layer profile + PCCS in SMT | layer profiles, PCCS | Z3 solve (s-min) | n/a | directly analogous | re-solve (D-HaX-CoNN) |
| Band / CoDL / OmniBoost [41-43] | online subgraph mapping | profiles | online | heuristic | n/a | runtime scheduler |
| PREMA / AI-MT / Planaria / Herald / MAGMA [44-48] | NPU multi-tenancy, BW balancing | accel. models | sim / GA | pairing heuristic | n/a | n/a |
| Multi-mode / FRCPSP / resource-dep. [50-53] | duration = f(resource share) | mode table | NP-hard; MIP/CP | per-mode | modes + `Cumulative`; buckets | depends on cap |

---

## Takeaways for XPU-RT

**Abstraction.** The best fit is *per-dispatch demand + shared capacity + a per-kind
piecewise slowdown curve*, i.e. Bubble-Up's sensitivity/pressure split with PCCS's
three-region curve in place of a linear coefficient. The pressure term should be **kind-pair
specific**, not rank-1. With s_v x p_a, the four (victim kind, aggressor kind) slowdowns must
satisfy S(X|A)·S(A|X) = S(X|X)·S(A|A). At the midpoints of the measured ranges, the cross-kind
product is several times the same-kind product (the extremes of the ranges barely overlap).
This points to an extra cross-kind term (interconnect crossing or QoS priority) that a 2x2
matrix (or a 4x4 cluster matrix) captures and rank-1 does not. Linear-in-width holds only in
PCCS's first region and saturates after that.

**Burst-level demand.** Average bandwidth (6.5 of 22 GB/s, which Gables would call
"no contention") is the wrong demand metric. Per-dispatch demand should be measured at
sub-millisecond windows (peak or p95 miss rate, read/write mix), because MSHR and write-back
buffer contention [16, 17] and pattern-dependent worst cases [26] bite well below the average
roof.

**Solver side.** Remove the outer solve/inflate fixed point.
- *Capacity form* (recommended first): give each dispatch a pressure demand per kind, cap the
  concurrent pressure per kind pair with `Cumulative` (or with an O(1) cap check in
  HEFT/SSGS), and cost each dispatch at its slowdown *at the cap*. One solve, no oscillation,
  and a pessimism controlled by the cap.
- *Mode form* (exact for 4 clusters): optional intervals per contention level, linked to the
  overlap literals, with the duration taken from a calibrated `Element` table, as in HaX-CoNN's
  SMT encoding.
- If the fixed point is kept, make it **monotone**: never deflate an inflation, and take the
  max over iterations, as RTA does. That operator converges.

**Run-time side.** The walker already provides PREM-like *phase alignment* through
time-triggered releases. Keep memory-heavy tagged groups from overlapping across kinds, and
use the TCM + AI DMA as the PREM prefetch path for A100 groups. To make the capacity form
*safe*, add MemGuard/BWLOCK-style throttling of the best-effort side, or better, MemPol-style
µs polling. This requires usable PMU miss counters on the X100 and A100, or Ssqosid/CBQRI QoS
hardware (both unverified for the K3).

**Calibration data.**
1. Per op group: a sub-ms PMU trace (LLC/L2 misses, write-backs, bandwidth peaks) on each kind
   and width.
2. Per victim kind: slowdown sweeps against controllable traffic generators. Run them per
   aggressor kind, aggressor cluster and width, and include write-heavy and mixed patterns,
   not only read hogs [26].
3. An additivity check: two aggressor clusters at once vs the sum of single ones.
4. Validation of predicted vs measured slowdown on actual table co-runs.

**Failure modes to test.**
- Bursts: the window average hides peaks, and regulation periods that are too coarse miss
  them.
- Non-linear saturation (the PCCS knee).
- Row-buffer and bank conflicts: bandwidth caps do not remove them, and they need the address
  map or PALLOC-style experiments.
- MSHR and write-back buffer limits: throttling by miss count may not help.
- Asymmetric arbitration or QoS between the X100 and A100 clusters: undocumented, it shows up
  as the cross-kind excess.
- Regulator overhead and granularity relative to 10-25 ms dispatches.
- Gang-width effects: more cores raise both pressure and sensitivity.

---

## References

1. H. Yun, G. Yao, R. Pellizzoni, M. Caccamo, L. Sha. MemGuard: Memory bandwidth reservation system for efficient performance isolation in multi-core platforms. RTAS 2013, pp. 55-64. https://experts.illinois.edu/en/publications/memguard-memory-bandwidth-reservation-system-for-efficient-perfor/
2. H. Yun, G. Yao, R. Pellizzoni, M. Caccamo, L. Sha. Memory bandwidth management for efficient performance isolation in multi-core platforms. IEEE Trans. Computers 65(2):562-576, 2016. doi:10.1109/TC.2015.2425889
3. H. Yun et al. BWLOCK: A dynamic memory access control framework for soft real-time applications on multicore platforms. IEEE Trans. Computers, 2017 (doi:10.1109/TC.2016.2640961). Preprint: arXiv:1502.02287. BWLOCK++ (GPU): arXiv:1712.08738.
4. A. Zuepke, A. Bastoni, W. Chen, M. Caccamo, R. Mancuso. MemPol: Policing core memory bandwidth from outside of the cores. RTAS 2023, pp. 235-248. https://dblp.org/rec/conf/rtas/ZuepkeBCCM23. Extended version: Real-Time Systems 60(3), 2024, doi:10.1007/s11241-024-09422-8
5. A. Saeed, D. Dasari, D. Ziegenbein, V. Rajasekaran, F. Rehm, M. Pressler, A. Hamann, D. Mueller-Gritschneder, A. Gerstlauer, U. Schlichtmann. Memory utilization-based dynamic bandwidth regulation for temporal isolation in multi-cores. RTAS 2022, pp. 133-145. https://researchr.org/publication/SaeedDZRRPHMGS22
6. C. Sullivan, A. Manley, M. Alian, H. Yun. Per-bank bandwidth regulation of shared last-level cache for real-time systems. RTSS 2024. doi:10.1109/RTSS62706.2024.00036; arXiv:2410.14003
7. F. Farshchi, Q. Huang, H. Yun. BRU: Bandwidth regulation unit for real-time multicore processors. RTAS 2020, pp. 364-375. doi:10.1109/RTAS48715.2020.00011
8. Arm. Arm Architecture Reference Manual Supplement: Memory System Resource Partitioning and Monitoring (MPAM), for Armv8-A (ARM DDI 0598). https://documentation-service.arm.com/static/60094f7c4ccc190e5e680146 ; Linux docs: https://docs.kernel.org/arch/arm64/mpam.html
9. Intel. Introduction to Memory Bandwidth Allocation. https://www.intel.com/content/www/us/en/developer/articles/technical/introduction-to-memory-bandwidth-allocation.html
10. P. Sohal, M. Bechtel, R. Mancuso, H. Yun, O. Krieger. A closer look at Intel Resource Director Technology (RDT). RTNS 2022, pp. 127-139. doi:10.1145/3534879.3534882
11. RISC-V International. RISC-V Capacity and Bandwidth QoS Register Interface (CBQRI) v1.0 (ratified 2024-07-02), https://docs.riscv.org/reference/cbqri/v1.0/index.html ; Ssqosid extension v1.0 (ratified 2024-06-29), https://docs.riscv.org/reference/isa/extensions/ssqosid/_attachments/riscv-ssqosid.pdf
12. P. Sohal, R. Tabish, U. Drepper, R. Mancuso. Profile-driven memory bandwidth management for accelerators and CPUs in QoS-enabled platforms. Real-Time Systems 58(3):235-274, 2022. doi:10.1007/s11241-022-09382-x
13. R. Pellizzoni, E. Betti, S. Bak, G. Yao, J. Criswell, M. Caccamo, R. Kegley. A predictable execution model for COTS-based embedded systems. RTAS 2011, pp. 269-279. doi:10.1109/RTAS.2011.33
14. C. Maia, G. Nelissen, L. Nogueira, L. M. Pinho, D. Gracia Pérez. Schedulability analysis for global fixed-priority scheduling of the 3-phase task model. RTCSA 2017. doi:10.1109/RTCSA.2017.8046313. (The AER origin, "Predictable flight management system implementation on a multicore processor", ERTS 2014, https://hal.archives-ouvertes.fr/hal-01121700, authors unverified.)
15. G. Yao, R. Pellizzoni, S. Bak, E. Betti, M. Caccamo. Memory-centric scheduling for multicore hard real-time systems. Real-Time Systems 48:681-715, 2012. doi:10.1007/s11241-012-9158-9
16. P. K. Valsan, H. Yun, F. Farshchi. Taming non-blocking caches to improve isolation in multicore real-time systems. RTAS 2016, pp. 161-172. doi:10.1109/RTAS.2016.7461361
17. M. G. Bechtel, H. Yun. Denial-of-service attacks on shared cache in multicore: Analysis and prevention. RTAS 2019, pp. 357-367. doi:10.1109/RTAS.2019.00037; arXiv:1903.01314
18. M. Becker, D. Dasari, B. Nikolić, B. Åkesson, V. Nélis, T. Nolte. Contention-free execution of automotive applications on a clustered many-core platform. ECRTS 2016, pp. 14-24. doi:10.1109/ECRTS.2016.14
19. J. Matějka, B. Forsberg, M. Sojka, P. Šůcha, L. Benini, A. Marongiu, Z. Hanzálek. Combining PREM compilation and static scheduling for high-performance and predictable MPSoC execution. Parallel Computing 85:27-44, 2019. doi:10.1016/j.parco.2018.11.002
20. B. Forsberg, L. Benini, A. Marongiu. HePREM: A predictable execution model for GPU-based heterogeneous SoCs. IEEE Trans. Computers 70(1):17-29, 2021. doi:10.1109/TC.2020.2980520
21. H. Kim, D. de Niz, B. Andersson, M. Klein, O. Mutlu, R. Rajkumar. Bounding memory interference delay in COTS-based multi-core systems. RTAS 2014, pp. 145-154. https://researchr.org/publication/KimNAKMR14
22. H. Yun, R. Pellizzoni, P. K. Valsan. Parallelism-aware memory interference delay analysis for COTS multicore systems. ECRTS 2015, pp. 184-195. doi:10.1109/ECRTS.2015.24; arXiv:1407.7448
23. D. Dasari, B. Andersson, V. Nélis, S. M. Petters, A. Easwaran, J. Lee. Response time analysis of COTS-based multicores considering the contention on the shared memory bus. IEEE TrustCom 2011, pp. 1068-1075. doi:10.1109/TrustCom.2011.146
24. M. Hassan, R. Pellizzoni. Analysis of memory-contention in heterogeneous COTS MPSoCs. ECRTS 2020, LIPIcs 165, 23. doi:10.4230/LIPIcs.ECRTS.2020.23
25. S. Altmeyer, R. I. Davis, L. Indrusiak, C. Maiza, V. Nélis, J. Reineke. A generic and compositional framework for multicore response time analysis. RTNS 2015, pp. 129-138. doi:10.1145/2834848.2834862
26. L. Carletti, G. Brilli, A. Capotondi, P. Valente, A. Marongiu. The importance of worst-case memory contention analysis for heterogeneous SoCs. arXiv:2309.12864, 2023.
27. S. Skalistis, A. Kritikakou. Timely fine-grained interference-sensitive run-time adaptation of time-triggered schedules. RTSS 2019. doi:10.1109/RTSS46320.2019.00030. (Dynamic extension: ECRTS 2020, doi:10.4230/LIPIcs.ECRTS.2020.4.)
28. H. Yun, R. Mancuso, Z.-P. Wu, R. Pellizzoni. PALLOC: DRAM bank-aware memory allocator for performance isolation on multicore platforms. RTAS 2014, pp. 155-166. doi:10.1109/RTAS.2014.6925999
29. R. Mancuso, R. Dudko, E. Betti, M. Cesati, M. Caccamo, R. Pellizzoni. Real-time cache management framework for multi-core architectures. RTAS 2013, pp. 45-54. doi:10.1109/RTAS.2013.6531078
30. T. Kloda, M. Solieri, R. Mancuso, N. Capodieci, P. Valente, M. Bertogna. Deterministic memory hierarchy and virtualization for modern multi-core embedded systems. RTAS 2019. doi:10.1109/RTAS.2019.00009
31. J. Mars, L. Tang, R. Hundt, K. Skadron, M. L. Soffa. Bubble-Up: Increasing utilization in modern warehouse scale computers via sensible co-locations. MICRO 2011, pp. 248-259. doi:10.1145/2155620.2155650
32. C. Delimitrou, C. Kozyrakis. Paragon: QoS-aware scheduling for heterogeneous datacenters. ASPLOS 2013, https://www.csl.cornell.edu/~delimitrou/papers/2013.asplos.paragon.pdf ; Quasar: Resource-efficient and QoS-aware cluster management. ASPLOS 2014, https://www.csl.cornell.edu/~delimitrou/papers/2014.asplos.quasar.pdf
33. O. Mutlu, T. Moscibroda. Stall-time fair memory access scheduling for chip multiprocessors. MICRO 2007, pp. 146-160. doi:10.1109/MICRO.2007.21
34. L. Subramanian, V. Seshadri, Y. Kim, B. Jaiyen, O. Mutlu. MISE: Providing performance predictability and improving fairness in shared main memory systems. HPCA 2013, pp. 639-650. https://www.pdl.cmu.edu/ftp/NVM/mise-hpca13.pdf
35. L. Subramanian, V. Seshadri, A. Ghosh, S. Khan, O. Mutlu. The application slowdown model: Quantifying and controlling the impact of inter-application interference at shared caches and main memory. MICRO 2015. https://users.ece.cmu.edu/~omutlu/pub/application-slowdown-model_micro15.pdf
36. H. Zhu, M. Erez. Dirigent: Enforcing QoS for latency-critical tasks on shared multicore systems. ASPLOS 2016, pp. 33-47. doi:10.1145/2872362.2872394
37. Y. Xu, M. E. Belviranli, X. Shen, J. Vetter. PCCS: Processor-centric contention-aware slowdown model for heterogeneous system-on-chips. MICRO 2021, pp. 1282-1295. doi:10.1145/3466752.3480101
38. M. D. Hill, V. J. Reddi. Gables: A roofline model for mobile SoCs. HPCA 2019, pp. 317-330. doi:10.1109/HPCA.2019.00047
39. I. Dagli, M. E. Belviranli. Shared memory-contention-aware concurrent DNN execution for diversely heterogeneous system-on-chips (HaX-CoNN). PPoPP 2024, pp. 243-256. arXiv:2308.05869; https://ppopp24.sigplan.org/details/PPoPP-2024-papers/26/
40. I. Dagli, A. Cieslewicz, et al. (Belviranli group, Colorado School of Mines). AxoNN: Energy-aware execution of neural network inference on multi-accelerator heterogeneous SoCs. DAC 2022. https://par.nsf.gov/biblio/10358753.
41. J. S. Jeong, J. Lee, D. Kim, C. Jeon, C. Jeong, Y. Lee, B.-G. Chun. Band: Coordinated multi-DNN inference on heterogeneous mobile processors. MobiSys 2022, pp. 235-247. https://github.com/mrsnu/band
42. F. Jia, D. Zhang, T. Cao, et al. (incl. Y. Liu, J. Ren, Y. Zhang). CoDL: Efficient CPU-GPU co-execution for deep learning inference on mobile devices. MobiSys 2022. doi:10.1145/3498361.3538932
43. A. Karatzas, I. Anagnostopoulos. OmniBoost: Boosting throughput of heterogeneous embedded devices under multi-DNN workload. arXiv:2307.03290, 2023 (DAC 2023 venue per secondary listing only).
44. Y. Choi, M. Rhu. PREMA: A predictive multi-task scheduling algorithm for preemptible neural processing units. HPCA 2020, pp. 220-233. doi:10.1109/HPCA47549.2020.00027
45. E. Baek, D. Kwon, J. Kim. A multi-neural network acceleration architecture (AI-MT). ISCA 2020, pp. 940-953. doi:10.1109/ISCA45697.2020.00081
46. S. Ghodrati et al. (incl. H. Esmaeilzadeh). Planaria: Dynamic architecture fission for spatial multi-tenant acceleration of deep neural networks. MICRO 2020. https://research.nvidia.com/publication/2020-07_planaria-dynamic-architecture-fission-spatial-multi-tenant-acceleration-deep
47. H. Kwon et al. Heterogeneous dataflow accelerators for multi-DNN workloads (Herald). HPCA 2021. arXiv:1909.07437; https://research.nvidia.com/publication/2021-02_heterogeneous-dataflow-accelerators-multi-dnn-workloads
48. S.-C. Kao, T. Krishna. MAGMA: An optimization framework for mapping multiple DNNs on multiple accelerator cores. HPCA 2022 (venue per secondary source). arXiv:2104.13997
49. R. Cavicchioli, N. Capodieci, M. Bertogna. Memory interference characterization between CPU cores and integrated GPUs in mixed-criticality platforms. ETFA 2017. doi:10.1109/ETFA.2017.8247615
50. P. Laborie, J. Rogerie, P. Shaw, P. Vilím. IBM ILOG CP optimizer for scheduling: 20+ years of scheduling with constraints at IBM/ILOG. Constraints 23(2):210-250, 2018. doi:10.1007/s10601-018-9281-x
51. S. Hartmann, D. Briskorn. An updated survey of variants and extensions of the resource-constrained project scheduling problem. EJOR 297(1):1-14, 2022. doi:10.1016/j.ejor.2021.05.004
52. A. Naber, R. Kolisch. MIP models for resource-constrained project scheduling with flexible resource profiles. EJOR 239(2):335-348, 2014. doi:10.1016/j.ejor.2014.05.036
53. A. Grigoriev, M. Sviridenko, M. Uetz. Machine scheduling with resource dependent processing times. Mathematical Programming 110(1):209-228, 2007. doi:10.1007/s10107-006-0059-3
54. Google OR-Tools. CP-SAT Python API (`CpModel.add_cumulative`, `add_no_overlap`, `add_reservoir_constraint`, `new_optional_interval_var`, `add_element`, `add_allowed_assignments`). https://or-tools.github.io/docs/pdoc/ortools/sat/python/cp_model.html
55. H. Topcuoglu, S. Hariri, M.-Y. Wu. Performance-effective and low-complexity task scheduling for heterogeneous computing (HEFT). IEEE TPDS 13(3):260-274, 2002.
