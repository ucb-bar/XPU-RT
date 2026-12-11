# vq-integ experiment scripts (2026-12-02)

Scripts of the vq-integ integration study on the VENTUNO Q: profiles, solves, gates and board runs of the
dynamic-workload components in the walker (tracker C687-C691, Q520). Work folder $XPURT_STUDY_ROOT/vq_integ (default
~/xpurt_studies; board folders /home/arduino/xpurt_*). Board work goes through the board arbiter (`$ARBITER`), agent
vq-integ.

- `gen_prof.py`, `gen_prof_s1.py`: in-walker profile tables (ft3 student, fused GPU YOLO, gmpc modes, emap)
- `mk_solve.py`, `solve.sh`, `solve_report.py`: perception-makespan solves (CP-SAT warm-best) and their placement /
  critical path; `mk_s1.py`: scenario-1 mode workloads (M0-M3)
- `gen_gates.py`: byte-equal gates of the new walker forms
- `gen_events.py`: language-event tables (SmolVLA chunks gap-filled into a solved plan's NPU idle time)
- `gen_pw.py`: warm-primitive tables
- `fdrun.sh`, `evrun.sh`, `s1run.sh`, `pwrun.sh`: one board run per arbiter job; `stage.sh`: the board build tree
- `fd_report.py` (forest_dog's metrics.py format), `ev_phase.py`, `s1_report.py`, `pw_report.py`, `plot_gantt.py`
Board-in-the-loop MPC: runtime/gpu_mpc/bil/.

ModelBlaster for these builds: ucb-bar/ModelBlaster branch `ventuno-scenarios` (acb68f87), the VENTUNO Q kernels and
harnesses merged from the same work (harness_k3ir layout). The zephyr-chipyard-sw submodule pin (e108f141) is
unchanged, so point the walker at that checkout: `make -C runtime/walker arm MB=<ModelBlaster ventuno-scenarios>`.
The board trees of this study were staged from plan-interpreter-layout copies (`stage.sh`).
