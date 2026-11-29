"""A17 CLIPSeg set: first 16 frames of a17/inputs/idsia200.json src, CLIPSegProcessor (CIDAS/clipseg-rd64-refined, 352)
pixel_values; fp32 refs via k3_eval clipseg_img.onnx ('a dirt path' embedding baked)."""
import json, numpy as np, onnxruntime as ort
from PIL import Image
from transformers import CLIPSegProcessor
O = "/scratch2/dima/vsros_sweep/a7_riscv/a17/inputs"
src = json.load(open(f"{O}/idsia200.json"))["src"][:16]
p = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
X = np.stack([p(images=[Image.open(f).convert("RGB")], return_tensors="np")["pixel_values"].astype(np.float32) for f in src])
s = ort.InferenceSession("/scratch2/dima/k3_eval/onnx/clipseg_img.onnx", providers=["CPUExecutionProvider"])
R = np.stack([s.run(None, {"pixel_values": x})[0].reshape(-1) for x in X]).astype(np.float32)
np.savez(f"{O}/clip16.npz", x=X, src=np.array(src)); np.save(f"{O}/clip16_ref.npy", R); print("clip", X.shape, R.shape)
