#!/usr/bin/env python3
"""ROS 2 arm configs board/up/cfg/<fam>.ros from specs/<fam>.json and results/placement.json; k3ir args and flags
as the walker's models.txt / k3_mmrt mkruns_ref NODE (same builds, attention and row-quantize modes, --pool 1)."""
import json
K = "/scratch2/dima/vsros_sweep/k3_synth"
ARGS = {
    "loco": "ddpm dlm/int8/pk.plan dlm/int8/pk.wblob dlm/int8/pk.cblob --win dlm/win_5.bin --sched dlm/sched_5.bin "
            "--temb dlm/temb.bin --pool 1 --fuse-rowq --attn 1",
    "viplanner": "run vipl/mixed_nhwc/pk.plan vipl/mixed_nhwc/pk.wblob vipl/mixed_nhwc/pk.cblob --in vipl/in1.bin --iters 1 --pool 1",
    "clipseg": "run clip/mixed/pk.plan clip/mixed/pk.wblob clip/mixed/pk.cblob --in clip/in1.bin --iters 1 --pool 1 --attn 6",
    "da2_depth_2hz": "run da2/mixed/pk.plan da2/mixed/pk.wblob da2/mixed/pk.cblob --in da2/in1.bin --iters 1 --pool 1 --attn 6",
    "smolvla": "chunk svla/mixall/vision.plan svla/mixall/vision.wblob svla/mixall/vision.cblob svla/mixall/prefix.plan "
               "svla/mixall/prefix.wblob svla/mixall/prefix.cblob svla/mixall/step.plan svla/mixall/step.wblob "
               "svla/mixall/step.cblob --obs svla/obs_L6.bin --temb svla/temb.bin --steps 5 --nobs 1 --pool 1 --attn 7",
}
P = json.load(open(f"{K}/results/placement.json"))
for fam in ("legged_nav", "legged_vla"):
    S = json.load(open(f"{K}/specs/{fam}.json"))
    lines = [f"# {fam}: NODE PERIOD_MS N_INST DEADLINE_MS CPUS BACKEND -- k3ir args (c1 blocks: results/placement.json)"]
    for n, v in S["networks"].items():
        b = P[fam]["blocks"][n]
        c = b["cpus"]
        cs = f"{c[0]}-{c[-1]}" if len(c) > 1 else str(c[0])
        be = "x100" if b["kind"] == "X" else "a100"
        lines.append(f"{n} {v.get('period', 0)} {v.get('num_instances', 1)} {v.get('window_duration', 0)} {cs} {be} -- {ARGS[n]}")
    open(f"{K}/board/up/cfg/{fam}.ros", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
