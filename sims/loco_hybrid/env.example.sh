# sims/loco_hybrid environment (k3-rocky): Dima's Isaac hybrid runner (riskybird-sim loco-hybrid-isaac @ 1cc849c) with the
# K3 in the loop. Copy, fill in, source before jobs/*.sh. Defaults are garden's.
export ISAAC_PY=${ISAAC_PY:-/scratch2/dima/miniforge3/envs/xpurt/bin/python}   # Isaac Sim 5.1 / Isaac Lab python
export RISKYBIRD_SIM=${RISKYBIRD_SIM:?set RISKYBIRD_SIM}                       # riskybird-sim worktree, branch k3-rocky
export CTRL_PY=${CTRL_PY:-/scratch2/dima/loco_hybrid/ctrl/venv/bin/python}     # controller venv (JAX, MuJoCo) for the servers
export IH=${IH:-/scratch2/dima/loco_hybrid/isaac_hybrid}                       # Dima's isaac_hybrid tree (read only)
export SNAP=${SNAP:-$IH/ctrl_snapshot/loco_hybrid} SNAP4=${SNAP4:-$IH/ctrl_snapshot_v4/loco_hybrid}
export LOCO_ASSETS=${LOCO_ASSETS:-/scratch2/dima/loco_hybrid/ctrl/assets}
export FT3=${FT3:-"--student_spec w=/scratch2/dima/dlm_fewstep/weights/ft_T3.pt,T=3,m=ddpm,ts=1.0"}
export OUT=${OUT:?set OUT}                                                     # res/ logs/ media/ cache/ traj/ gmpc/
export GMPC_LIB=${GMPC_LIB:-$OUT/gmpc/libgmpc_s1cap.so}                        # host planner (jobs/build_gmpc.sh)
export ARBITER=${ARBITER:-/scratch2/sam/arbiter/bin/arbiter}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
