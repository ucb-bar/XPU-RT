# vq-concurrent (2026-12-02): dynamic-workload components together on the VENTUNO Q

Work folder $XPURT_STUDY_ROOT/vq_concurrent (default ~/xpurt_studies; tabs/, out/, results/); these are its generator,
analysis and arbiter job scripts (board access through the board arbiter, `$ARBITER`, only).

- Measurement A: SmolVLA action-chunk events (walker `hchunk` model) beside the forest_dog NPU chain (YOLO, DA-V2 +
  CLIPSeg -> ViPlanner at 10 Hz, DiffuseLoco student at 50 Hz) at perception rungs R0 / R2 / R3 / R5; XPU-RT gap-fit
  list (gen_conc.py tabs) vs the base5 baseline (one NPU lane per network). report_a.py.
- Measurement B: NPU chain + sampling MPC on the GPU (walker `gmpc` model) + fp16 NEON student (vq-neon16 walker),
  isolated vs concurrent; NEON MPC beside the NPU chain's proxy thread; GPU / NPU latency vs idle gap (j_wake.sh).
  report_b.py.
- plot_gantt_conc.py: per-core Gantt (scripts/plot_k1_trace_gantt.py renderer) with GPU, CPU-process and NPU HMX / HVX
  (htp unit trace) rows.
