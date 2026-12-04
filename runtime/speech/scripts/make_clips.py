"""Synthetic speech commands for the speech front end (no recordings of people): Piper TTS (piper-tts 1.8, GPL-3, used
as an external tool only) with two voices: en_US-ljspeech-high (LJ Speech, public domain) and en_US-libritts_r-medium
(LibriTTS-R, CC BY 4.0; three speakers), length_scale 1.2 (a calm command pace). Output, 16 kHz mono int16 WAV:
  cmd_<k>_<voice>.wav     the utterance alone (trimmed to the voiced part + 50 ms)
  stream_<k>_<voice>.wav  1.5 s of low-level noise, the utterance, 1.0 s of noise (VAD + end-of-utterance tests)
  clips.json              text, voice, utterance start / end in the stream, duration
  python make_clips.py VOICES_DIR OUT_DIR"""
import sys, os, json, numpy as np, soundfile as sf
from scipy.signal import resample_poly
from piper import PiperVoice, SynthesisConfig
V, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
CMDS = ["take the left branch", "take the right branch", "stop at the next person", "go to the tree", "turn around",
        "follow the trail", "go back to the start", "stop", "walk faster", "slow down", "go to the bench",
        "stop at the next junction", "turn left at the big rock", "keep going straight", "wait here",
        "come back to me", "go around the person on the left", "head towards the bridge", "pause for a moment",
        "continue down the hill",
        "take the left branch and then stop at the next person", "walk to the tree on the right and wait there",
        "turn around and go back to the start of the trail", "follow the person in the red jacket",
        "keep going straight until you reach the bridge", "slow down there are people ahead of you",
        "stop at the junction and take the right branch", "go around the fallen tree on the left side"]
VOICES = [("ljspeech", "en_US-ljspeech-high", None), ("lt0", "en_US-libritts_r-medium", 0),
          ("lt1", "en_US-libritts_r-medium", 123), ("lt2", "en_US-libritts_r-medium", 456)]
rng = np.random.default_rng(0); meta = []; loaded = {}
for k, text in enumerate(CMDS):
    for tag, model, spk in VOICES:
        if model not in loaded: loaded[model] = PiperVoice.load(f"{V}/{model}.onnx")
        v = loaded[model]
        a = np.concatenate([c.audio_int16_array for c in v.synthesize(text, syn_config=SynthesisConfig(speaker_id=spk, length_scale=1.2))]).astype(np.float32) / 32768
        sr = v.config.sample_rate
        x = resample_poly(a, 160, sr // 100).astype(np.float32)          # 22050 -> 16000
        e = np.convolve(np.abs(x), np.ones(160) / 160, "same"); on = np.nonzero(e > 0.02 * e.max())[0]
        x = x[max(on[0] - 800, 0): on[-1] + 800]
        x = 0.5 * x / (np.abs(x).max() + 1e-9)
        noise = lambda n: (0.003 * rng.standard_normal(n)).astype(np.float32)
        s = np.concatenate([noise(24000), x + noise(len(x)), noise(16000)])
        sf.write(f"{O}/cmd_{k:02d}_{tag}.wav", (x * 32767).astype(np.int16), 16000)
        sf.write(f"{O}/stream_{k:02d}_{tag}.wav", (np.clip(s, -1, 1) * 32767).astype(np.int16), 16000)
        meta.append(dict(k=k, text=text, voice=tag, dur_s=len(x) / 16000, utt_start_s=1.5, utt_end_s=1.5 + len(x) / 16000))
json.dump(meta, open(f"{O}/clips.json", "w"), indent=1)
d = np.array([m["dur_s"] for m in meta]); print(len(meta), "clips, duration s min/median/max", d.min().round(2), np.median(d).round(2), d.max().round(2))
