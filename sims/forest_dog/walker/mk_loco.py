"""mk_loco.py WORKDIR: the prio200 / prio100 walker tables: the xpurt_y10 perception table on HTP lane 16 plus the
diffusion policy (5 DDPM steps, one `qddpm` unit) released every 20 ms with a 20 ms deadline on HTP lane 17, at QNN
priority 200 (model lochi, the NPU yields to it) or 100 (loclo). Needs $VQ_TOOLS (mm_tools.py)."""
import os, sys
sys.path.insert(0, os.environ["VQ_TOOLS"])
import mm_tools as mt
W = sys.argv[1]
base = mt.read_table(f"{W}/stage/tabs/xpurt_y10.table")
LOCO_MS, T, H = 2.85, 20.0, 100.0          # isolated walker profile of the 5-step policy (HTP fp16)
for arm, model in (("prio200", "lochi"), ("prio100", "loclo")):
    ents = []
    for e in base["ents"]:
        ents.append(mt.Entry(id=e["id"], node=base["nodes"][e["node"]][0], inst=e["inst"], group=e["group"], job=e["job"],
                             u0=e["u0"], u1=e["u1"], start=e["start"], dur=e["dur"], rem=e["rem"], rel=e["rel"], dl=e["dl"],
                             root=e["root"], cpus=e["cpus"], preds=list(e["preds"])))
    nodes = [tuple(n) for n in base["nodes"]] + [("loco", model, T, T)]
    nj = base["njobs"]; n = int(H / T); b = len(ents)
    for k in range(n):
        prev = (b + k - 1, 0) if k else (b + n - 1, 1)
        ents += mt.chain_entries("loco", [[0, 16]], [17], job_base=nj + k, eid_base=len(ents), inst=k, durs=[LOCO_MS],
                                 start=k * T, period=T, D=T, prev_last=prev)
    mt.write_table(f"{W}/stage/tabs/{arm}.table", H, 200, 2, 0.0, nodes, nj + n, ents,
                   comment=f"forest_dog xpurt_y10 perception on HTP lane 16 + diffusion policy every 20 ms on HTP lane 17 at QNN priority {model}")
    print(arm, len(ents))
