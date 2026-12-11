# Migration to the canonical walker (after 2026-12-04)

Names (Dima): the **plan interpreter** runs packed ModelBlaster IR plans at run time; the **codegen executor** runs
generated per-dispatch functions. In this branch the executor is `exec/interp/xw_interp.c` and the binaries are
`build/xw_interp_<target>`. ModelBlaster's rename is on branch `plan-interp-rename` (below); the Fig 5.10 trees keep
their old names.

Nothing here runs before the RSS deadline. The Fig 5.10 builds (K1 vsros-k1 / k1a41, K3 vsros-a9-k3 binary
820a3bc8, VENTUNO vsros-a9-ventuno, FireSim vsros-firesim) stay as they are; every board move below is a new
build with a new label, and the old results stay the record of the walker they ran.

## Order

1. **Merge the walker** (XPU-RT `canonical-walker` -> main) after review. ModelBlaster needs no change for K3,
   VENTUNO and host builds (the interpreter already isolates its walker behind its mm entry and the team hooks). After
   that, the interpreter's legacy mm walker (`interp/core/mb_interp_mm.c`) is frozen. The interpreter's Makefile targets can then build from
   XPU-RT's sources (`XW=` path) or keep building the legacy interpreter walker for reproductions. Delete its source only after every board has moved.
2. **K3 (first, lowest risk: same semantics).** Build `make k3 MB=<ModelBlaster at the K3 kernel round's commit>`
   from runtime/walker. Gate: the dc16 host tests, the parity test, then one board A/B per walker build with the same
   tables and plans, through Sam's arbiter: per-walker dispatch order identical, dumps byte-identical, and gate-lag
   and per-group duration distributions within noise of the legacy interpreter walker binary.
   - Reruns: none needed for Fig 5.10 if the A/B matches. New K3 cells (Q480 legged reruns, k3-kern-m5, Q481
     static int8) use the canonical build from the start.
   - Branches to merge back into ModelBlaster main first: vsros-a9-k3-dc16 (MMTABLE 3 / dc / args / dc-mix, already
     carried by the canonical executor; the merge brings mm_tools.py `dc_nodes` and the dc kernels), k3-dconv,
     vsros-a9-k3 (board launchers).
3. **VENTUNO.** `make ventuno` on the board (same QNN / ORT options as the interpreter's target). The htp / aocl kinds
   need HX / AO staging, as in `ventuno_a9`; add a `ventuno_a9` target mirroring ModelBlaster's when the first
   A9-style rebuild is due.
   - Gate: A/B against the vsros-a9-ventuno binary on one A9 cell (teams, team-dyn, HTP proxy lane).
   - Branches to merge: ventuno-xpurt is already in main (e108f141); vsros-a9-ventuno (htp worker sleep change
     23f800a1 is a timing change: keep it out of the A/B or label it).
4. **K1: route (b), the codegen executor with K1's own kernels** (Dima, 2026-12-01, Q483). K1's IME has different
   properties from the K3's, so K1 kernels are optimised separately; route (a), the plan interpreter with K3-style
   kernels on K1, is dropped. (The probe that preceded the decision, arbiter job 3ee54f: the K3 build's X100 kernels on
   K1 hit SIGBUS (misaligned access) in im2col on both clusters and SIGILL in the IME linear on cores 4-7.)
   - Route (b) is built: tools/xw_codegen_ingest.py turns a K1 static-walker build's schedule table and program into an
     MMTABLE (per-worker order, gang harts, gates, same-epoch wait edges, zero-cost entries on a no-op unit), and
     tools/xw_codegen_main.py generates the driver that links that build's per-model objects with the codegen executor
     and the pool shim. The K1 walker semantics change from the static walker: strict order instead of run-ahead, and
     no release tick. So every presented K1 XPU-RT cell needs a rerun: the primary rows (k1a26 / k1a41 families, ~10
     cells x 3 seeds), the shard cells (A34), and the k1a41 per-dispatch-impl cells (MMTABLE 3 impl replaces
     `--impl-backends`).
   - Board A/B (2026-12-01, k1a27 3net / control_mix / tight_loop_hot builds, static walker vs this route, 3 + 3
     interleaved, then again with one warm epoch): outputs identical in every run, 0 order violations, per-master-hart
     order identical on the measured epoch (one hart differs on control_mix: 5 run-ahead skips of the static walker),
     makespan within 0.02-0.05 ms. Resolved (rerun after the fix below): misses 0 / 2 / 7-8 canonical vs 0 / 2-3 / 6
     static walker, makespans equal within 0.03 ms. The cause was the driver's inputs, not the walker: the first
     drivers linked the cell's `ros_objs`, the ROS 2 arm's objects, whose yolov8 model was built without
     MODELBLASTER_USE_POOL (serial). The walker builds compile model.c with the pool path; the k1a27sh candidates'
     objects (the same model sources) have it. tools/xw_codegen_main.py now refuses objects without the pool path.
     First-round record: more deadline misses with the canonical walker (3net 7 vs 0, control_mix 15
     vs 2-3, tight_loop_hot 7-8 vs 6, the same count in every run). Single-hart dispatches cost the same; gang dispatches
     take 2.2-2.3x longer in total. Ruled out: wake latency (100 us / 1 ms spins change nothing) and run-ahead (5 skips).
     Found: hart 0 leads 57 gang entries per epoch, all of them dispatches that call a pool-parallel kernel
     (parallel_conv2d_s8_pc_sharded: forks only when `pool != NULL && N == 1 && threads > 1`), but the canonical
     walker counts only 18 forks per epoch there (also under qemu), so about two thirds of the gang dispatches run
     single-threaded on the master. Next: count, per dispatch, the pool the kernel sees (shim instrumentation; the
     build host's cross toolchain used for these builds was removed on 2026-12-01, rebuild needs the SpacemiT toolchain from
     scripts/setup_spacemit_toolchain.sh), then fix the codegen executor's pool binding.
   - Next: generate the driver from the build (ingest emits the model glue next to the table) instead of reading
     symbols from objects; per-dispatch impls (k1a41: rvv / ime tables) as the MMTABLE 3 impl field.
5. **FireSim / Chipyard (Zephyr).** The executor is `exec/codegen` with the generated models. Steps:
   - ingest: emit per-model `DISPATCH_FNS` tables + bind glue and an MMTABLE (one-shot: `epochs 1` with gates over the
     horizon, as today) compiled with `xw_table.py to-c`;
   - app: link `xw_core.c`, `xw_os_zephyr.c`, `xw_exec_codegen.c`, `xw_mbpool_shim.c` instead of the generated
     walker and `modelblaster_pool.c`; Kconfig as tests/zephyr_app/prj.conf plus the FireSim overlay
     (`firesim_chipyard_quad_hetero_q31.conf`: 4 CPUs, CPU mask pin-only, V);
   - port the FireSim-only fixes into the canonical app: the IRQ guard around kernel calls (`XPURT_IRQ_GUARD`, as an
     executor option), no print inside the run window (XWREC lines are printed after the drain already), the HTIF
     exit with a code (`xw_os_zephyr_exit` is weak for this), the compact trace for > 5000 entries, and eager OP-V;
   - Gemmini: a Gemmini dispatch is a unit on a CPU hart (the kernel drives the accelerator), so no proxy hart is
     needed. A Gemmini proxy kind is the K3 / VENTUNO HTP pattern if one is wanted later;
   - model storage (main-session input): plan / blobs linked into the image, a static arena from offline liveness
     planning, weights pre-packed offline per target, no run-time prepare (DESIGN.md 2.5). For codegen models this
     is already the case; for the plan interpreter on Zephyr it needs an `mbpi_load_graph_mem` + pack_ir.py arena / pre-pack output.
   - Gate: Spike / qemu functional run of a real codegen model under the canonical app (outputs equal to today's
     walker), then FireSim on F2 (long runs fan out to F2) for one cell per arm.
   - Reruns: every presented FireSim XPU-RT cell (14 singleton + 9 A28 shard cells). Semantics change for gangs
     (walker-thread teams instead of pool helpers + hart mutexes), gating (roots, not `dispatch_id 0`), waits
     (stamps + parking lot instead of `k_sem`), and priorities. The micro-ROS arm does not change.
   - Status (branch canon-firesim, 2026-12-03/04): done. App `apps/zephyr_codegen` (7c45a8fe..0163fc51); gates 1-2 on
     Spike, gate 3 on the U250 (3net_quad shard = legacy walker, 46.318 vs 46.318 ms; 3net_hetero +1.9 % from Gemmini
     per-channel conv kernel cycles, not the walker: TODO_gaps C844), gate 4 (late vs lost wakes) on the U250 with the
     MMDEADLINE test (cc9f7c56): 0 lost wakes. FireSim keeps one-shot with an untimed warm pre-pass in both arms (Q608).
     Rerun on F2 (canonical 0163fc51, micro-ROS warm 60ea9c49), 2 runs per cell, all deterministic (r1 = r2): 27 Fig 5.10
     rows + perception_heavy quad / rvvpair + bimodal hetero / quad / rvvpair (heft_edf plans); 75k-entry tables need a
     96 MiB kernel heap (CONFIG_HEAP_MEM_POOL_SIZE), the walker allocates one team per entry.

## Reruns at a glance

| board | walker change | reruns implied |
| --- | --- | --- |
| K3 | none in semantics (same core) | none if the board A/B matches; new cells on the canonical build |
| VENTUNO | none in semantics | none if the A/B matches |
| K1 | static program -> canonical (order, gating, gangs, epochs) | all presented K1 XPU-RT cells |
| FireSim | strict generator -> canonical (gangs, gating, waits, priorities) | all presented FireSim XPU-RT cells (23) |

## ModelBlaster branches to merge back (into main, in this order)

1. vsros-a9-k3-dc16 (walker MMTABLE 3, dc copies, args, dc-mix; mm_tools dc_nodes; kern_dconv), then k3-dconv
   (kernels; e817c98c is on dc16's base already).
2. vsros-a9-k3 (A9 launchers), vsros-a9-ventuno (htp lane; label the worker sleep change).
3. The K1 sweep's static-walker fixes (a1ba2350, 649e14dc) only if option (b) above keeps the ingest path; they do
   not touch the canonical walker.
4. vsros-firesim (c10424d5: IRQ guard, composite fixes, OP-V, compact trace) into main, then move its walker-side
   fixes into the canonical Zephyr app as listed in step 5.

## ModelBlaster: the plan-interpreter rename

Done on a local branch, not merged: ModelBlaster `plan-interp-rename` (off k3-kern-m5 4d7779d7, the K3 sweep's
current source). Old to new paths: `harness_k3ir/` -> `interp/`, `src/k3ir.c` -> `core/mb_interp.c`, `src/k3ir.h` ->
`core/mb_interp.h`, `src/k3mm.c` -> `core/mb_interp_mm.c`, binary `build/k3ir_<t>` -> `build/mb-interp_<t>`,
API `k3x_*` / `k3mm_*` / generic `k3_*` -> `mbpi_*`.

- Layout: `core/` (interpreter, legacy mm walker, rowinv), `backends/ref` (reference kernels, the numerics model),
  `backends/k3` (one K3 back end with both core kinds: X100 and A100 paths chosen at prepare time; kern_opt, kern_attn,
  kern_f16 + kern_dconv, kern_s8), hooks `backends/neon` and `backends/htp` (the VENTUNO kinds move there when the
  ventuno line is rebased), `compat/` (old-name header).
- API: the interpreter's generic types and runtime calls (graph, op, tensor, prep, range_fn, parallel, pool, remote,
  ref_run, esz, ptr, now_ns, kind_names, cur_team, rowinv, backend), the exported helpers and the walker hooks take the
  `mbpi_` prefix. The K3 back end's own knobs keep `k3_` (there k3 names the target).
- One-release compatibility: the old directory name is a symlink to `interp/`, each `build/mb-interp_<t>` gets an
  old-name symlink, and `compat/` holds the old header with the old names as macros (old-name walker source compiles
  through it). Deliberately unchanged: machine-read output tokens (the banner, RESULT / MMMODEL / UNIT / OPTIME lines),
  the board TCM lock files and their environment variable (shared with running old binaries), the profile names
  mm_tools.py writes into XPU-RT profile trees, the as-deployed `ros2/` and `vsros_a9_board/` records, and `notes/`.
- Verified on the host against 4d7779d7: run (dronet, mlp), ddpm (loco) and mm `--dump` outputs byte-identical;
  stdout identical outside timing fields (the two ROWINV lines of the two kinds may swap, as before); tests_mm walker,
  dc_table, args and dc_mix (renamed vs unrenamed as REF) pass. Host, Spike, spike_ime and K3 cross builds link.

After 2026-12-04: merge plan-interp-rename (or replay it on main after vsros-a9-k3-dc16 / k3-dconv / k3-kern-m5 are
merged), rebase the ventuno line into `backends/neon` and `backends/htp`, move board kits to the new binary names in
the same release, drop the compatibility names in the next one, and drop `xw_interp_mb.h`'s old-tree map here.
Provenance that records old names (Fig 5.10 binaries and md5s, tracker rows, notes) keeps them.

## Open items for Dima (logged in TODO_gaps)

- Whether FireSim keeps one-shot or moves to static-cyclic (warm + measured epochs, as K3 / VENTUNO).
- Late vs lost wake check on Zephyr hardware (lane tables showed safety timeouts with the need met under qemu
  TCG: delayed wakes under priority preemption are expected; confirm on FireSim). Done on FireSim (C635): every
  suspect is a timeout that fired before the wake was sent (MMDEADLINE cross), 0 lost wakes.
