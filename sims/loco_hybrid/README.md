# sims/loco_hybrid: the Isaac hybrid locomotion runner with the SpacemiT K3 in the loop (k3-rocky)

This copies Dima's Isaac hybrid setup as-is: riskybird-sim `loco-hybrid-isaac` @ `1cc849c`, run with
`isaac_hybrid/jobs/{job,servers,v4}.sh`. The pieces:
- **Student:** the few-step blind student (`ft_T3`, `--student_spec`) runs inside the Isaac process.
- **MPC:** runs in plan-server processes (gmpc CPU planner, v4 s1cap build).
- **Elevation map:** a map-server process (EMC).
- **Board timing:** applied as a per-mode action latency (`--lat`).

The K3 takes the place of the MPC plan server:
- `runtime/gpu_mpc_ih/tools/gmpc_serve.c`: Dima's isaac gmpc tree plus the port-2 K3 fixes.
- `gmpc_k3_server.py` (riskybird-sim, branch `k3-rocky`): the same plan-server protocol, with the library calls
  proxied to the board.

## Setup
```
source /scratch2/sam/rockydata/hil/hil_env.sh     # garden; elsewhere copy env.example.sh
git -C /scratch2/sam/sim/riskybird-sim worktree add $RISKYBIRD_SIM -b k3-rocky 1cc849c   # then the k3-rocky commits
bash jobs/build_gmpc.sh                            # Dima's host planner -> $GMPC_LIB
make -C ../../runtime/gpu_mpc_ih k3 CROSS=$CROSS && cp ../../runtime/gpu_mpc_ih/build_k3/gmpc_serve $GMPC_SERVE_BIN
```

## Runs
| what | command |
|---|---|
| frame / map check | `jobs/servers.sh 0 6000 6090 emc`, then `isaac_hybrid.py --scenario hfgrid --cells stairs:0.3,rubble:0.5 --map emc --map_port 6090 --check` |
| Dima's cells (student, fixed v4 gmpc), host | `jobs/p0_cells.sh` |
| K3 session (holds the board) | `board_k3/submit_serve.sh 3600`, wait for `SERVING on` in `$ARBITER tail ID`; end early: `touch $GMPC_K3_SOCK.stop` |
| fixed v4 gmpc cells, MPC on the K3 (`--lat none`, `--lat k3board`) | `jobs/p2_cells.sh` (session up) |
| course settle cache, seed 0 | `jobs/job.sh settle_course_s0 0 9000 none --scenario course --levels 5 --num_envs 3 --physics rigid --gravel_physics rigid --seed 0 --settle_cache $OUT/cache/course_s0.npz --arb student --max_s 0.1` |
| course v4 arms | `jobs/course.sh ventuno` (Dima's VENTUNO model), `jobs/course.sh k3` (K3 model), `jobs/course.sh k3board` (session up: measured) |
| planner A/B (host library vs a K3 server) | `tools/ab.sh TAG "--sock $GMPC_K3_SOCK --pin 0,1,2,3,4,5,6,7" --n 20 --terrain flat` (`GMPC_THREADS=8`) |
| results side by side | `$CTRL_PY tools/cmp_res.py A.json B.json ...` |

Outputs go to `$OUT`:
- `res/<tag>.json`: per env success / fell / x / t, mode ticks, `mean_hook_latency_ms`, and `board_plans` (t,
  board plan_ms, config).
- `logs/`, `media/<tag>.mp4` (chase camera, env 1), `traj/`, `progress.log`.

## Latency modes (`isaac_hybrid.py --lat`)
- **`ventuno`:** Dima's VENTUNO tables (Adreno MPC, NPU student).
- **`k3`:** modelled from ModelBlaster `notes/k3_rocky/REPORT.md`.
  - MPC: gmpc on 8 X100 cores. N256 H25 D4 = 26.0 ms, D2 = 13.3; other configs scaled by rollout work.
  - Student: 4.6 ms, the 2-step transformer in fp16 on 8 A100 cores at 50 Hz. The ft3 student itself is not yet
    ported.
- **`k3board`:** the MPC term is the board's measured plan_ms of each env's last plan; the student term is as in `k3`.

In every mode the 20 ms tick the planner convention already models is subtracted. Sim time pauses while the board
plans.

## Board notes
- One `gmpc_serve` runs per plan-server connection (`socat fork`). Each process's threads place themselves on the CPUs
  its server sends (`--pin` / `GMPC_K3_PINS`; thread 0 is the main thread, so X100 CPUs only).
- `k3board` runs use one plan server on the 8 X100 cores, shared in turn by the envs (one-robot timing). `course.sh`
  runs one Isaac job at a time in that mode.
- **Numerics:** the K3 build drops `-ffast-math` and contracts FMAs (port 2's flags). Its plans differ from the host
  library exactly as an x86 build with those flags does: nodes max 0.025 on flat terrain, about 0.7 on rough
  (contact chaos).
- Through the proxy, a host-built `gmpc_serve` is byte-identical to the host library.

## The loop through the XPU-RT walker (`--board walker`, branch k3-rocky-walker)
The student, the map and the MPC run in one set of walker mode tables on the K3 instead of the standalone `gmpc_serve`
/ `emap_serve` servers; the runner picks the mode, the board's table decides when each job runs.

- **Tables:** `tools/mk_k3loco.py $RD/wtabs/serve --stu-units 373` writes one MMTABLE per v4 mode (ids = the runner's
  ORDER: M0_blind, M0_look, M1_watch, M2_mpc_lo, M3_mpc_hi), `models.txt` and `serve_spec.txt`. Student on A100 8-15
  every tick (after the tick's map update), emap on A100 15 (5 / 10 Hz), gmpc on X100 0-7 (M1 shadow 10 Hz, M2 / M3
  50 Hz; M3's 26 ms is longer than its period on purpose, so it misses). MPC deadline 2 periods, `--shed 1`.
- **Walker build:** `runtime/walker: make k3 MB=.. CROSS=.. GM=../gpu_mpc_ih EM=../emap` (and `make host ..` for local
  checks); the gmpc `ih` form (recorded open + request files) and the emap form.
- **Session:** `board_k3/submit_walker.sh TAG` (one arbiter job: stages the walker + files, relays one connection on
  `$WALKER_SOCK` to `mb-interp mm --tables .. --mode-epochs 8000 --mode-latch-us 0 --shed 1 --serve-periodic ..
  --window-ms 20`, no `--fifo`; the stderr trace comes back as `$RD/out/TAG/serve.err`).
- **One run:** `jobs/walker_run.sh TAG <isaac_hybrid args>` opens the session, runs `isaac_hybrid.py --board walker`
  (one env, `--modes v4`), then draws `$OUT/media/TAG_gantt.png` (tools/plot_walker_gantt.py --trace: the tables as
  scheduled vs the board's K3MMTRACE, virtual time = sim time).
- **Per tick** the runner sends one window: the mode id, the latest MPC request (GmpcDial.plan_fn's record: state,
  61 x 61 patch from the board's map, command, seed, Ndiffuse, warm-start nodes) and the latest depth frame + pose.
  The board answers with every job done in the window. A plan started in tick kk and done in tick k is applied
  at k, shifted k - kk ticks; its action delay is its arrival within tick k (none when k = kk, as `--lat k3board`).
  The map patch is cut from the board's last map update. The student action is computed in Isaac (the K3 runs the
  ported stairs 1b student as load) with the delay of the board's student entry. In an MPC mode the student acts
  until the board's first plan arrives (mode switches latch at the board's epoch boundary).
- **Checks:** `--walker_exec "<host walker command>"` runs the same loop against a local host walker;
  `--walker_dump F.npz` saves each window's MPC request and the board's outputs for replay against `gmpc_serve`.
