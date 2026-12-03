"""stu_replay.py DUMP.npz: the board student of an `isaac_hybrid.py --board walker --walker_dump` run (walker wire stu,
mk_k3loco --stu ft3) against the fp32 PyTorch ft_T3 sampler on the same records (cond | x_T | noise): action error at
chunk index 8 in action units, as ModelBlaster notes/k3_rocky/scripts/err.py. Env: ModelBlaster dlm_student
(MB_DLM_CKPT etc., /scratch2/sam/rockydata/ft3_env.sh)."""
import sys, json, numpy as np, torch
from modelblaster.models import dlm_student as D

z = np.load(sys.argv[1], allow_pickle=True)
s, _ = D._parts(); ts = D.timesteps(); S = len(ts)
ins = [np.asarray(r, np.float32) for r in z["stu_in"]]; jobs = z["jobs"]
outs = {}                                           # window k -> the board's final x of the job that started in it
for k, js in zip(z["k"], jobs):
    for w, by, st, t0, t1, y in js:
        if w == "stu" and st == 0: outs[int(t0 // 20.0)] = np.asarray(y, np.float32)
a_sc, a_off = s.a_scale.cpu().numpy(), s.a_off.cpu().numpy()
e8, n = [], 0
with torch.no_grad():
    for k, rec in zip(z["k"], ins):
        if int(k) not in outs: continue
        cond = torch.from_numpy(rec[:360].reshape(1, 8, 45)); x = torch.from_numpy(rec[360:552].reshape(1, 16, 12).copy())
        for i, t in enumerate(ts):
            eps = s.model(x, torch.tensor(t), cond)
            nz = torch.from_numpy(rec[552 + 192 * i:552 + 192 * (i + 1)].reshape(1, 16, 12).copy())
            # the glue with the recorded noise (sched.step draws its own): the rows of make_ddpm.py / the walker
            pt = t - s.sched.Tn // S
            a_t = float(s.sched.ac[t]); a_p = float(s.sched.ac[pt]) if pt >= 0 else 1.0
            b_t, b_p = 1 - a_t, 1 - a_p; ca = a_t / a_p; cb = 1 - ca
            x0 = ((x - b_t ** .5 * eps) / a_t ** .5).clamp(-1, 1)
            x = a_p ** .5 * cb / b_t * x0 + ca ** .5 * b_p / b_t * x + (max(b_p / b_t * cb, 1e-20) ** .5 * nz if t > 0 else 0)
        ref = (x[0].numpy() - a_off) / a_sc; got = (outs[int(k)].reshape(16, 12) - a_off) / a_sc
        e8.append(np.abs(ref[8] - got[8]).max()); n += 1
e8 = np.array(e8)
print(json.dumps({"ticks": n, "idx8_maxerr_median": float(np.median(e8)), "p95": float(np.percentile(e8, 95)), "max": float(e8.max())}))
