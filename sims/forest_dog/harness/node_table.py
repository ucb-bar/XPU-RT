"""Node tables for the ViPlanner stacks (16-core RISC-V workload spec): one table per stack.
  python node_table.py results/bench > results/node_tables.md
"""
import json, os, sys
B = sys.argv[1]
C = json.load(open(os.path.join(B, "bench_1core.json")))["nodes"]
G = json.load(open(os.path.join(B, "bench_gpu.json")))
GN = G["nodes"]; L = json.load(open(os.path.join(B, "loco_1core.json")))
LN = L["nodes"]
m = lambda d, k: f"{d[k]['median_ms']:.2f}" if k in d else "-"
gm = lambda v: f"{v / 1e9:.2f} G"


def row(name, rate, inp, out, params, macs, cpu, gpu, note):
    return f"| {name} | {rate} | {inp} | {out} | {params} | {macs} | {cpu} | {gpu} | {note} |"


v, cs, sf = C["viplanner"], C["clipseg_multi"], C["segformer_b0_cs"]
da, da2 = C["dav2_metric_s_252x448"], C["dav2_metric_s_280x378"]
S = LN["dlm_student"]; T = LN["teacher_trot"]
rows = {
 "vip": row("ViPlanner (release checkpoint)", "10 Hz", "depth 1x360x640 + semantic RGB 3x360x640 + goal 3", "5 keypoints + fear (spline -> 51 points)",
            f"{v['params'] / 1e6:.1f} M", gm(v["macs"]) + f" (depth encoder {gm(v['macs_depth_encoder'])}, semantic encoder same, decoder rest)",
            m(v, "cpu_fp32"), f"{m(GN['viplanner'], 'gpu_fp32')} (FP16 {m(GN['viplanner'], 'gpu_fp16')})", "two ResNet-18-style encoders run in parallel; batch 1 conv"),
 "clip": row(f"CLIPSeg rd64-refined, {cs['prompts']} prompts (track A / C semantics)", "10 Hz", "RGB 352x352", f"{cs['prompts']} logit maps -> ViPlanner classes",
             f"{cs['params'] / 1e6:.1f} M (vision + decoder; text embeddings precomputed)", gm(cs["macs"]) + f" (ViT-B/16 image encoder {gm(cs['macs_image_encoder'])} + {gm(cs['macs_decoder_per_prompt'])} per prompt)",
             m(cs, "cpu_fp32"), m(GN["clipseg_multi"], "gpu_fp32"), "image encoder once, decoder once per prompt (prompts independent)"),
 "sf": row("SegFormer-B0 Cityscapes (track A candidate)", "10 Hz", "RGB 512x1024", "19 classes -> ViPlanner classes", f"{sf['params'] / 1e6:.2f} M", gm(sf["macs"]),
           m(sf, "cpu_fp32"), m(GN["segformer_b0_cs"], "gpu_fp32"), "not selected unless stated"),
 "da": row("Depth Anything V2 metric outdoor S (track C)", "10 Hz", "RGB 252x448", "metric depth -> 360x640, ground-plane scale", f"{da['params'] / 1e6:.1f} M", gm(da["macs"]),
           m(da, "cpu_fp32"), f"{m(GN['dav2_metric_s_252x448'], 'gpu_fp32')} (FP16 {m(GN['dav2_metric_s_252x448'], 'gpu_fp16')}, used)", f"K3 port shape 280x378: {gm(da2['macs'])}, 1-core {m(da2, 'cpu_fp32')} ms"),
 "scale": row("ground-plane depth scale", "10 Hz", "depth (bottom 30 %, stride 4), camera height", "1 scale", "0", "~20 k flops", "<0.5 (numpy, not benchmarked)", "-", "median of ~2 k ratios"),
 "sem": row("semantic colouring (class -> ViPlanner RGB)", "10 Hz", "class map 360x640", "RGB 360x640", "0", "lookup", m(C["semantic_colourise"], "cpu"), "-", "per pixel"),
 "fol": row("path follower (release PathFollower port)", "50 Hz", "51-point path, base pose", "vx, wz", "0", "~400 flops", f"{C['path_follower']['cpu']['median_ms']:.3f}", "-", "trivial"),
 "skill": row("skill selector + clamp", "50 Hz", "vx, wz", "skill code + clamped command", "0", "~20 compares", "<0.01", "-", "trivial"),
 "stu": row("diffusion student (DiffuseLoco method), 10 DDPM steps", "50 Hz", "8 x 45 history", "16 x 12 action chunk (index 8)", f"{S['params'] / 1e6:.2f} M",
            f"{S['macs_per_control_step_10steps'] / 1e9:.2f} G ({S['macs_per_denoise_analytic'] / 1e6:.0f} M per pass, analytic)", m(S, "cpu_full_10steps"), m(S, "gpu_full_10steps"),
            "10 sequential denoising passes; over the 20 ms budget on one core"),
 "tea": row("teacher MLP (trot; reference arm)", "50 Hz", "47", "12 joint offsets", f"{T['params']}", f"{T['macs']}", m(T, "cpu"), m(T, "gpu"), "3 dense layers"),
 "pd": row("joint PD", "200 Hz", "12 targets + joint state", "12 torques", "0", "48", "inside physics", "-", "per joint"),
}
hdr = ["| node | rate | input | output | params | MACs per call | 1-core latency median (ms) | GPU latency median (ms) | notes |", "|---|---|---|---|---|---|---|---|---|"]
print(f"CPU: {json.load(open(os.path.join(B, 'bench_1core.json')))['cpu']}, one core (taskset), 1 thread, FP32 PyTorch, batch 1. "
      f"GPU: {G['gpu']} (idle), batch 1. MACs = torch FlopCounterMode FLOPs / 2 (conv, matmul, attention). Closed loop ran on an L40S; "
      "per-call in-loop GPU times are in the held-out tables.\n")
for nm, keys in (("Track A: CLIPSeg -> ViPlanner -> diffusion locomotion (GT depth in the study; on a robot: a depth camera)", ["clip", "sem", "vip", "fol", "skill", "stu", "pd"]),
                 ("Track C: DA-V2-metric-S + CLIPSeg -> ViPlanner -> diffusion locomotion", ["da", "scale", "clip", "sem", "vip", "fol", "skill", "stu", "pd"]),
                 ("Reference / candidates", ["tea", "sf"])):
    print(f"\n### {nm}\n"); print("\n".join(hdr)); print("\n".join(rows[k] for k in keys))
tot = lambda ks: sum(C[k]["macs"] for k in ks)
print(f"\nPer 10 Hz perception + planning tick: track A {tot(['clipseg_multi', 'viplanner']) / 1e9:.1f} GMAC, "
      f"track C {tot(['clipseg_multi', 'viplanner', 'dav2_metric_s_252x448']) / 1e9:.1f} GMAC; i.e. {tot(['clipseg_multi', 'viplanner']) / 1e8:.0f} / "
      f"{tot(['clipseg_multi', 'viplanner', 'dav2_metric_s_252x448']) / 1e8:.0f} GMAC/s at 10 Hz, plus the student's "
      f"{S['macs_per_control_step_10steps'] * 50 / 1e9:.1f} GMAC/s at 50 Hz.")
