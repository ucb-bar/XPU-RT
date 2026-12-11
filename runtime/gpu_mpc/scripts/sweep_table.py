"""Tables from gmpc_bench sweep logs (GMPC lines): CSV of every measurement, markdown latency tables per
(backend, model, substeps) and the configurations that fit a 20 ms (50 Hz) / 10 ms (100 Hz) budget.
Fit rule: the periodic run at that period (released every 20 / 10 ms, wait mode 3) has p90 wall time <= the period; the
bench runs the periodic mode only when the back-to-back median is below 0.9 x the period.
Usage: sweep_table.py LOG... [--csv out.csv] [--md out.md]"""
import argparse, csv, re, sys
from collections import defaultdict


def parse(files):
    rows = []
    for f in files:
        for ln in open(f, errors="replace"):
            if not ln.startswith("GMPC model="):
                continue
            d = dict(kv.split("=", 1) for kv in ln.split()[1:] if "=" in kv)
            for k in list(d):
                try:
                    d[k] = float(d[k])
                except ValueError:
                    pass
            d["log"] = f
            rows.append(d)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+"); ap.add_argument("--csv"); ap.add_argument("--md")
    a = ap.parse_args()
    rows = parse(a.logs)
    if a.csv:
        keys = sorted({k for r in rows for k in r})
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    out = []
    groups = defaultdict(list)
    for r in rows:
        groups[(r["be"], r["model"], int(r["nsub"]))].append(r)
    for (be, model, ns), rs in sorted(groups.items()):
        b2b = {(int(r["N"]), int(r["H"]), int(r["nd"])): r for r in rs if r["mode"] == "b2b"}
        per = {(int(r["N"]), int(r["H"]), int(r["nd"]), int(r["period"])): r for r in rs if r["mode"] == "periodic"}
        Ns = sorted({k[0] for k in b2b}); Hs = sorted({k[1] for k in b2b}); Ds = sorted({k[2] for k in b2b})
        title = f"{be.upper()} {model} (substeps {ns})" if model == "full" else f"{be.upper()} {model}"
        out.append(f"\n#### {title}: plan latency, ms (back-to-back median; 50 Hz periodic p90 in brackets)\n")
        out.append("| N \\ H x Nd | " + " | ".join(f"H{h} Nd{d}" for h in Hs for d in Ds) + " |")
        out.append("|---" * (1 + len(Hs) * len(Ds)) + "|")
        for n in Ns:
            cells = []
            for h in Hs:
                for d in Ds:
                    r = b2b.get((n, h, d))
                    if not r:
                        cells.append("-"); continue
                    p = per.get((n, h, d, 20))
                    cells.append(f"{r['wall_med']:.2f}" + (f" [{p['wall_p90']:.2f}]" if p else ""))
            out.append(f"| {n} | " + " | ".join(cells) + " |")
        # throughput / efficiency at the largest configuration
        best = max(b2b.values(), key=lambda r: r["ticks_per_s"])
        out.append(f"\nPeak throughput {best['ticks_per_s'] / 1e6:.2f} M sample-ticks/s ({best['ticks_per_s'] * ns / 1e6:.2f} M physics steps/s), "
                   f"{best['gflops']:.1f} GFLOP/s issued, at N={int(best['N'])} H={int(best['H'])} Nd={int(best['nd'])} "
                   f"(wall {best['wall_med']:.2f} ms, device {best['dev_med']:.2f} ms).")
        for P in (20, 10):
            fit = [k for k, r in per.items() if k[3] == P and r["wall_p90"] <= P]
            if not fit:
                out.append(f"\nFits {1000 // P} Hz: none."); continue
            # Pareto front: for each (H, Nd) the largest N that fits
            front = defaultdict(int)
            for n, h, d, _ in fit:
                front[(h, d)] = max(front[(h, d)], n)
            s = ", ".join(f"H{h}/Nd{d}: N<={front[(h, d)]}" for h, d in sorted(front))
            out.append(f"\nFits {1000 // P} Hz (periodic p90 <= {P} ms), largest N per (H, Nd): {s}.")
    text = "\n".join(out) + "\n"
    if a.md:
        open(a.md, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
