# Migration to the canonical walker (after 2026-12-04)

Nothing here runs before the RSS deadline. The Fig 5.10 builds (K1 vsros-k1 / k1a41, K3 vsros-a9-k3 binary
820a3bc8, VENTUNO vsros-a9-ventuno, FireSim vsros-firesim) stay as they are; every board move below is a new
build with a new label, and the old results stay the record of the walker they ran.

## Order

1. **Merge the walker** (XPU-RT `canonical-walker` -> main) after review. ModelBlaster needs no change for K3,
   VENTUNO and host builds (k3ir.c already isolates the walker behind `k3mm_main` and the team hooks). After that,
   ModelBlaster's `harness_k3ir/src/k3mm.c` is frozen. The harness_k3ir Makefile targets can then build from
   XPU-RT's sources (`XW=` path) or keep building k3mm for reproductions. Delete k3mm.c only after every board has moved.
2. **K3 (first, lowest risk: same semantics).** Build `make k3 MB=<ModelBlaster at the K3 kernel round's commit>`
   from runtime/walker. Gate: the dc16 host tests, the parity test, then one board A/B per walker build with the same
   tables and plans, through Sam's arbiter: per-walker dispatch order identical, dumps byte-identical, and gate-lag
   and per-group duration distributions within noise of the k3mm binary.
   - Reruns: none needed for Fig 5.10 if the A/B matches. New K3 cells (Q480 legged reruns, k3-kern-m5, Q481
     static int8) use the canonical build from the start.
   - Branches to merge back into ModelBlaster main first: vsros-a9-k3-dc16 (MMTABLE 3 / dc / args / dc-mix, already
     carried by the canonical executor; the merge brings mm_tools.py `dc_nodes` and the dc kernels), k3-dconv,
     vsros-a9-k3 (board launchers).
3. **VENTUNO.** `make ventuno` on the board (same QNN / ORT options as harness_k3ir's target). The htp / aocl kinds
   need HX / AO staging, as in `ventuno_a9`; add a `ventuno_a9` target mirroring ModelBlaster's when the first
   A9-style rebuild is due.
   - Gate: A/B against the vsros-a9-ventuno binary on one A9 cell (teams, team-dyn, HTP proxy lane).
   - Branches to merge: ventuno-xpurt is already in main (e108f141); vsros-a9-ventuno (htp worker sleep change
     23f800a1 is a timing change: keep it out of the A/B or label it).
4. **K1.** Two choices, decided with Dima (logged as a [?]):
   - (a) k3ir on K1: `make` a K1 target (rvv kernels, no IME; the K1 placement is mb_placement's plain pin). This
     needs k3ir RVV kernels tuned for the X60 (VLEN 256); the K1 results then come from k3ir kernels, not the
     codegen kernels.
   - (b) the codegen executor on Linux: build the K1 codegen models with `exec/codegen` +
     `xw_mbpool_shim.c` (ingest emits the per-model dispatch tables and the bind glue instead of the static program;
     the table comes from the XPU-RT schedule, e.g. a `sched_to_table` for codegen dispatch graphs).
   - Either way the K1 walker semantics change: strict order instead of run-ahead, k3mm root gating, no release
     tick, and cyclic epochs if used. So every presented K1 cell needs a rerun: the primary rows (k1a26 / k1a41
     families, ~10 cells x 3 seeds), the shard cells (A34), and the k1a41 per-dispatch-impl cells (MMTABLE 3 impl
     replaces `--impl-backends`).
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
     is already the case; for k3ir on Zephyr it needs a `k3x_load_graph_mem` + pack_ir.py arena / pre-pack output.
   - Gate: Spike / qemu functional run of a real codegen model under the canonical app (outputs equal to today's
     walker), then FireSim on F2 (long runs fan out to F2) for one cell per arm.
   - Reruns: every presented FireSim XPU-RT cell (14 singleton + 9 A28 shard cells). Semantics change for gangs
     (walker-thread teams instead of pool helpers + hart mutexes), gating (roots, not `dispatch_id 0`), waits
     (stamps + parking lot instead of `k_sem`), and priorities. The micro-ROS arm does not change.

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

## Open items for Dima (logged in TODO_gaps)

- K1 route: k3ir kernels on the X60 (a) or the codegen executor (b).
- Whether FireSim keeps one-shot or moves to static-cyclic (warm + measured epochs, as K3 / VENTUNO).
- Late vs lost wake check on Zephyr hardware (lane tables showed safety timeouts with the need met under qemu
  TCG: delayed wakes under priority preemption are expected; confirm on FireSim).
