"""A17: fp32 DA-V2 refs on a17/inputs/da2_nyu654_x.npy (k3_eval da2o_S_280x378.onnx, host CPU EP)."""
import numpy as np, onnxruntime as ort
O = "/scratch2/dima/vsros_sweep/a7_riscv/a17/inputs"; X = np.load(f"{O}/da2_nyu654_x.npy")
so = ort.SessionOptions(); so.intra_op_num_threads = 8
s = ort.InferenceSession("/scratch2/dima/k3_eval/onnx/da2o_S_280x378.onnx", so, providers=["CPUExecutionProvider"])
R = np.stack([s.run(None, {"image": x})[0].reshape(-1) for x in X]).astype(np.float32); np.save(f"{O}/da2_nyu654_ref.npy", R); print(R.shape)
