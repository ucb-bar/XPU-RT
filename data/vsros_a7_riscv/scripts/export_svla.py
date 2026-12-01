#!/usr/bin/env python3
"""A7 legged: SmolVLA (gate checkpoint D2 ckpt_015000, L6 prompt) vision / prefix / step parts -> ONNX, from the
same smolvla_split re-statement the deployed k3ir builds were extracted from (smolvla_gate/mb/tree).
Then checks the ONNX chunk (vision -> prefix -> 5 Euler steps) against each observation's lerobot fp32 chunk."""
import glob, json, os, sys
import numpy as np, torch
out = sys.argv[1]
from modelblaster.models import smolvla_split as S
p = S._parts(); c = p.cfg
obs = sorted(glob.glob("/scratch2/dima/smolvla_gate/results/i8/w/obs/L6/*.pt"))
o = torch.load(obs[0], weights_only=False)
pix, lang, state, noise = (o[k].float() for k in ("pixels", "lang", "state", "noise"))
with torch.no_grad():
    img = p.vision(pix); kv = p.prefix(img, lang, state)
    te = S.time_embedding(1.0, c)
    v = p.step(kv, noise, te)
for name, m, ins, names in (("vision", p.vision, (pix,), ["pixels"]), ("prefix", p.prefix, (img, lang, state), ["img_emb", "lang_emb", "state"]),
                            ("step", p.step, (kv, noise, te), ["kv", "x_t", "time_emb"])):
    torch.onnx.export(m, ins, f"{out}/svla_{name}.fp32.onnx", input_names=names, output_names=["out"], opset_version=17,
                      do_constant_folding=True, dynamo=False)
    print(name, [list(t.shape) for t in ins], flush=True)
temb = np.stack([S.time_embedding(1.0 + s * (-1.0 / 5), c).reshape(-1).numpy() for s in range(5)]).astype(np.float32)
temb.tofile(f"{out}/svla_temb.bin")
json.dump(dict(obs=[os.path.basename(x) for x in obs], ckpt=os.environ.get("MB_SMOLVLA_MODEL"), lang=c.lang, img=c.img),
          open(f"{out}/svla.meta.json", "w"), indent=1)
