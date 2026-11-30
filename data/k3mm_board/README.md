# K3 navigation stacks: board kit for the k3ir mm walker

Everything `scripts/k3_walker_feedback/run_k3mm_stacks.sh` copies to the K3 to run stacks A and C2 (loco =
DiffuseLoco student, ViPlanner, CLIPSeg, DA-V2) on the k3ir mm walker.

| Path | What |
|---|---|
| `bin/k3ir_mm` | the walker binary the board results were measured with: k3_mmkopt build (k3-mm-kernopt `f9c6dbf0`). Its source is ModelBlaster `harness_k3ir` (`src/k3mm.c` and the kernels); ModelBlaster main carries a newer version of it (HTP / Adreno lanes, priority lanes), so rebuilding from main gives a different walker |
| `models.txt` | model lines for loco, vipl, clip, da2 (paths relative to the run directory) |
| `dlm/`, `vipl/`, `clip/`, `da2/` | packed plans, weight blobs and inputs (`pk.plan / pk.wblob / pk.cblob`, `in1.bin`, ...) |
| `idle.sh` | per-CPU idle check run before every board run |
| `tabs/d_<S>_int.txt` | contention-aware fixed-point schedules of `data/k3_mmkopt` (reference) |
| `tabs/k_<S>_<solver>.txt` | solver schedules of the K3 stacks comparison (`scripts/memctn_solver_compare.sh`) |

Tables are converted and traces analyzed with ModelBlaster's `harness_k3ir/mm_tools.py` (main):
`mm_tools.py table SCHED SPEC data/k3_mmkopt/groups.json --nodes loco=loco,viplanner=vipl,clipseg=clip,da2_depth_2hz=da2
--out tabs/k_<S>_<solver>.txt --epochs 32 --warm 2`. Specs: `data/k3_mmrt/specs/g_<S>.json`; groups: `data/k3_mmkopt/groups.json`; node map
`loco=loco,viplanner=vipl,clipseg=clip,da2_depth_2hz=da2`. Two weight blobs are over 50 MB (clip 73 MB, vipl 71 MB).
