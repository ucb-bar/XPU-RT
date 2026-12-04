# vq-rt-gantt experiment scripts (2026-12-02)

Real-time Gantt of the combined dynamic workload on the VENTUNO Q (QCS8275). The work folder is /scratch2/dima/vq_rt_gantt (paths are absolute, as run), and the board dir is /home/arduino/dima_vq_rt_gantt. Board work goes through Sam's arbiter (agent vq-rt-gantt, qcom, priority 2).

- `common.py`: models file, board paths and unit counts.
- `gen_gate.py`: numerics gate tables. `gen_prof.py`: in-walker profile chains.
- `mk_solve.py` + `solve.sh`: per-mode CP-SAT solves (E2, E5, V, G).
- `gen_rt.py`: mode tables, including the language-event composites (LP, LA, LR).
- `scenario.json`: the timeline and both arms' mode sequences.
- `analyze.py`: misses, utilisation, command latency and switch lags. `gantt.py`: the figures.
- `mkjob.sh` / `sub.sh`: write a job, then submit it in a separate command. `stage_htp.sh`: builds and stages the DSP skel.
