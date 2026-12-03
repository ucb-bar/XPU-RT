# vq-integ2 experiment scripts (2026-12-02)

vq-integ2 = vq-integ + the gmpc CPU+GPU split (idle-opt-vq-cpugpu) + the Q540 k_upd fence (vq-gpu-mpc 0b7942a6), with the
split as a walker form (NAME@S) and as a device of the XPU-RT solver (kind S). Work folder /scratch2/dima/vq_integ2 (paths
are absolute, as run); board dir /home/arduino/dima_vq_integ2. Board work goes through the arbiter (/scratch2/sam/arbiter),
agent vq-integ2, p2; a job file is written by one command (`mkjob.sh`, `bil_mkjobs.sh`) and submitted by a later one
(`sub.sh`, `bil_one.sh`, `bil_all.sh`).

- `gen_g2.py`, `cmp_g2.py`: gates (GPU forms with GMPC_FLAG_VERIFY vs gmpc_bench --wait 0 / 3; CPU forms; split forms vs
  gmpc_bench --backend split with the same GMPC_SPLIT_NG)
- `gen_p3.py`, `prof_p3.py`: in-walker split profiles (ng sweep, proxy / inline, released at the mode rate)
- `solve.sh` (GRP = groups file): xw_vq_devices gen / spec / CP-SAT / table with the split offered
- `s1_report.py`: mode-run switch cost per arm (m_<tables>_<np|pw>)
- `gen_bil2.py`, `bil_mkjobs.sh`, `bil_session.sh`, `bil_remote.sh`, `bil_one.sh`, `bil_all.sh`: board-in-the-loop sessions
  (client runtime/gpu_mpc/bil/bil_run.py, now with per-plan board timing); `bil_report2.py`: fixed build vs vq-integ's
  sessions vs the host runs; `bil_gantt.py`: per-plan Gantt from the walker trace + the client's plan timing
