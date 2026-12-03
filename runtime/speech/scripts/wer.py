"""WER and exact-command accuracy from speech_bench asr output (ASRCLIP lines).
  python wer.py LOG [LOG ...]   -> per log: clips, WER (word edit distance / reference words), exact match rate
Normalisation: lower case, punctuation removed, whitespace collapsed."""
import re, sys
def norm(s): return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip().split()
def ed(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[len(b)]
for f in sys.argv[1:]:
    E = N = ok = n = 0; bad = []
    for l in open(f):
        m = re.search(r"text \|(.*)\| ref \|(.*)\|", l)
        if not l.startswith("ASRCLIP") or not m: continue
        h, r = norm(m.group(1)), norm(m.group(2)); e = ed(r, h); E += e; N += len(r); n += 1; ok += e == 0
        if e: bad.append(f"{' '.join(r)} -> {' '.join(h)}")
    print(f"{f}: clips {n} WER {100 * E / max(N, 1):.1f} % exact {ok}/{n}" + ("" if not bad else "  e.g. " + " | ".join(bad[:3])))
