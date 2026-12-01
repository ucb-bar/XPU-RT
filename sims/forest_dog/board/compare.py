"""compare.py GPU_RUN_DIR BOARD_RUN_DIR: per arm, a GPU run of the README command next to the same command with --board,
as a markdown table."""
import json, sys, numpy as np
A, B = sys.argv[1], sys.argv[2]
ld = lambda d: {r["arm"]: r for r in map(json.loads, open(f"{d}/out.jsonl"))}
ga, ba = ld(A), ld(B)
f = lambda v, n=2: "-" if v is None else (f"{v:.{n}f}" if isinstance(v, float) else str(v))
rows = [("outcome", lambda r: r["outcome"]), ("episode time (s)", lambda r: f(r["t"], 1)),
        ("progress", lambda r: f(r["progress"], 3)), ("mean cross-track error (m)", lambda r: f(r["xte_mean"], 3)),
        ("min distance to a person (m)", lambda r: f(r["min_person_dist"], 2)), ("soft contacts", lambda r: f(r["soft_contacts"], 0)),
        ("planning steps", lambda r: str(r["vip"]["n"])),
        ("seg / depth / planner ms per step", lambda r: " / ".join(f(r["vip"]["ms"][k] / max(1, r["vip"]["n"]), 1) for k in ("seg", "dep", "vip"))),
        ("safety: halt s / slow s", lambda r: f"{f(r['vip']['safety']['halt_s'], 1)} / {f(r['vip']['safety']['slow_s'], 1)}" if r["vip"].get("safety") else "-"),
        ("safety: frames with person / in corridor", lambda r: f"{r['vip']['safety']['frames_person']} / {r['vip']['safety']['frames_corridor']}" if r["vip"].get("safety") else "-"),
        ("safety: nearest person seen (m)", lambda r: f(r["vip"]["safety"]["min_r"], 2) if r["vip"].get("safety") else "-")]
for arm in ga:
    g, b = ga[arm], ba.get(arm)
    print(f"\n### {arm}\n\n| | GPU | VENTUNO Q in the loop |\n|---|---|---|")
    for name, fn in rows:
        print(f"| {name} | {fn(g)} | {fn(b) if b else '-'} |")
    if b and b["vip"].get("board"):
        bo = b["vip"]["board"]; lat = np.array(bo["lat_ms"]); n = max(1, bo["n"])
        print(f"| board chain delay applied, median / p95 / max ms | - | {np.median(lat):.1f} / {np.percentile(lat, 95):.1f} / {lat.max():.1f} |")
        print(f"| board ms per step: seg / depth / YOLO / planner | - | " + " / ".join(f"{bo['ms'][k] / n:.1f}" for k in ("seg", "dep", "yolo", "vip")) + " |")
        L = bo["link"]; print(f"| link round trip per call (not applied), ms | - | {L['rtt_ms_sum'] / max(1, L['calls']):.0f} |")
