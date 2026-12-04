"""clips.json -> speech_bench LIST (TSV: stream.wav, utterance.wav, utt_start_s, utt_end_s, text) with paths under BASE.
  python make_list.py CLIPS_DIR BASE OUT.tsv"""
import json, sys
d, base, out = sys.argv[1:4]
with open(out, "w") as f:
    for m in json.load(open(f"{d}/clips.json")):
        t = f"{m['k']:02d}_{m['voice']}"
        f.write(f"{base}/stream_{t}.wav\t{base}/cmd_{t}.wav\t{m['utt_start_s']:.4f}\t{m['utt_end_s']:.4f}\t{m['text']}\n")
