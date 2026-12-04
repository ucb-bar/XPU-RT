"""Forms of the ASR job (voice command, Whisper tiny.en) on the VENTUNO Q, with their measured costs, and the per-mode choice
between them (whisper-npu, 2026-12-03; Dima admitted the NPU encoder form the same day: word-identical transcripts, cosine
>= 0.99999 vs fp32).

Both forms are event work (never shed; carried across tables; explicit failure after the per-command deadline) and give the
same text up to the NPU form's fp16 encoder (112-clip set: word-identical, 1 punctuation difference).

  cpu  whisper.cpp q8_0, audio_ctx 750: encoder + decoder on the A78C x4 team (walker `asr` form; one entry, 0.53 s)
  npu  the encoder (ModelBlaster fp16 plan t750l, all 79 ops on the NPU) as a schedulable NPU job (`wenc` form, 7 op-range
       groups), whisper.cpp's mel and decode on a CPU placement (`asrn` form: unit 0 mel, unit 1 decode through the
       external-encoder hook)

Choice per mode (choose()), in order:
  1. A78C contended: the cpu form's team overlaps protected periodic work on the A78C inside the ASR window (e.g. the split
     MPC v4m3@S on the A78C x4): npu, if its NPU insertion is feasible (deadlines kept, within the NPU cap). A team event
     beside protected work fails explicitly in the walker (C786 a), so the cpu form would lose the command.
  2. NPU tight: the npu form's insertion is infeasible, or it leaves less than NPU_HEADROOM_MIN of a cap window under the
     NPU cap: cpu (the A78C are free in this mode).
  3. Otherwise npu (ASR under the high-rate load 0.17 s p99 vs 0.53 s, and the A78C stay free).
"""
from __future__ import annotations

NPU_HEADROOM_MIN = 0.05     # of a cap window; the cap itself (0.91) already keeps ~1 % below the board's NPU saturation

# measured costs (ms); sources in SOURCES
FORMS = {
    "cpu": {
        "walker_forms": ["asr"],
        "event": True,
        "costs": {"a78c_x4": {"p50": 529.0, "p90": 549.9, "under_load_p50": 510.0, "under_load_p99": 535.0},
                  "a78c_x1": {"p50": 1753.0}, "a55_x4": {"p50": 2038.0}},
    },
    "npu": {
        "walker_forms": ["asrn", "wenc"],
        "event": True,
        "costs": {
            "wenc_npu": {"burst": 6.9, "dcvs_default": 36.7, "in_walker_groups": [1.30, 1.13, 0.83, 0.99, 1.10, 1.25, 0.99]},
            "mel": {"a78c_x4": 2.7, "a78c_x1": 5.2, "a55_x2": 21.0, "a55_x1": 34.0},
            "decode": {"a78c_x4": 63.6, "a78c_x1": 193.3, "a55_x2": 451.3, "a55_x1": 830.3},
            "decode_clip_set_p50": {"a78c_x4": 82.1, "a78c_x1": 192.4, "a55_x4": 255.1, "a55_x2": 453.4, "a55_x1": 846.3},
            "asr_under_load": {"a78c_x4": {"p50": 165.3, "p99": 171.3}},
        },
    },
}
SOURCES = {
    "cpu": "vq-rt-gantt p12 in-walker p50 529 ms, p90 549.9 (LA / LR calibration); vq-rt-gantt-hs a04 under the R2 20 Hz "
           "load 510 / 535 ms (p50 / p99, 21 samples); vq-newcomp / whisper-npu g01 speech_bench (1 A78C, 4 A55)",
    "npu": "whisper-npu g01 (htp run, encoder 6.9 burst / 36.7 default DCVS; speech_bench mel + decode on 112 clips per "
           "placement), w02 (in-walker medians, clip cmd_00: mel, decode, 7 encoder groups), r01 (20 commands beside R2 20 Hz "
           "frames: ASR 165 / 171 ms p50 / p99)",
}


def choose(a78c_contended: bool, npu_feasible: bool, npu_peak: float, npu_cap: float,
           headroom_min: float = NPU_HEADROOM_MIN) -> tuple[str, str]:
    """the ASR form of one mode. a78c_contended: the cpu form's A78C team overlaps protected periodic work in its window;
    npu_feasible: the npu form's encoder groups insert into the NPU list keeping every held deadline (and the cap where the
    plan has one); npu_peak: the highest modelled NPU utilisation of a cap window with the encoder inserted."""
    head = npu_cap - npu_peak
    if a78c_contended:
        if npu_feasible:
            return "npu", f"A78C contended (protected work on the cpu form's team); npu fits (NPU peak {npu_peak:.3f} <= cap {npu_cap})"
        return "cpu", "A78C contended but the npu form does not fit the NPU either: cpu (the command may fail; ladder)"
    if not npu_feasible or head < headroom_min:
        return "cpu", (f"NPU tight: npu form {'infeasible' if not npu_feasible else f'leaves {head:.3f} < {headroom_min} under the cap'}"
                       f" (peak {npu_peak:.3f}, cap {npu_cap}); A78C free")
    return "npu", f"neither tight (NPU headroom {head:.3f} >= {headroom_min}, A78C free): npu (lower latency, A78C left free)"
