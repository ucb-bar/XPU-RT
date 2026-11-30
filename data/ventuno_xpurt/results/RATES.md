# VENTUNO XPU-RT stacks: rates and arms (pre-declared 2026-11-28 16:45 PST, before any stack run on the board)

Nodes, edges and timing semantics as the K3 stacks (XPU-RT data/toplevel/k3_stacks/stack_{A,B,C2}.json). Models on
the VENTUNO: loco = diffusion student HTP FP16 (5 DDPM steps, host glue; k3ir int8 reference kernels on the A78 as
the CPU alternative), viplanner = HTP W8A8 16-bit decoder (QNN GPU FP16 as the alternative), clipseg = CLIPSeg HTP
FP16 in 4 segments (clip4), da2_depth_2hz = DA-V2 HTP FP16 in 3 segments (da2t), smolvla = SmolVLA INT8 vision +
prefill + 5 decode steps (latency only, zero inputs).

| stack | node | declared (= K3) | VENTUNO rate (x) |
|---|---|---|---|
| A | clipseg / viplanner / loco | 2 Hz D500 / 5 Hz D200 / 50 Hz D20, H 1000 | 10 Hz D100 / 20 Hz D50 / 50 Hz D20, H 100 |
| B | smolvla / viplanner / loco | 1 Hz D1000 / 5 Hz D200 / 50 Hz D20, H 1000 | 5 Hz D200 / 20 Hz D50 / 50 Hz D20, H 200 |
| C2 | da2 / clipseg / viplanner / loco | 2 / 2 / 5 / 50 Hz, H 1000 | 10 Hz D100 / 10 Hz D100 / 20 Hz D50 / 50 Hz D20, H 100 |

Why the x rates: at the K3 rates the HTP is 15-30 % loaded (every stack trivially feasible once long graphs are
segmented); the x rates load it to 65-91 % (periodic-profile sums: A 68 %, B 65 %, C2 91 %), so placement and order
matter. Chosen from the isolated profiles only.

Arms (each 20 s, 3 interleaved runs, SCHED_OTHER: the board allows no RT priority without system changes):
- W-per: XPU-RT table (auto picker, core-time price auto) from the periodic isolated profile (one job per 250 ms), one
  HTP lane (proxy thread on CPU 3), drop-doomed shedding.
- W-iso: same with the back-to-back isolated profile.
- W-mc: W-per + the VENTUNO memctn parameter file (GPU <-> HTP coupling from the co-run probes).
- c1-eq: one HTP lane (proxy thread) per node, every job released at k * period, all contexts QNN priority 100: the
  HTP arbitrates (the analogue of independent processes / ROS nodes calling QNN); nothing shed.
- c1-prio: c1-eq with the student's context at priority 200 (HTP graph yield).
Metrics: mm_tools analyze (misses, drops, p50/p99 response, student jitter, path age). Predicted = the table's
planned response (vq_tools predict) and the memctn re-timing where used.
