"""Spoken-command events for the forest_dog closed loop (scenario 2, language command while navigating).

Per env, an episode carries one COMMAND utterance (the forest_lang episode's instruction, or a stop command) at a random
time, and optionally FALSE ONSETS (speech that is not a command to the robot). Each utterance is a TTS clip with known
speech onset / end (speech_table.json from lang_event/code/make_speech.py: duration, Silero VAD onset and
end-of-utterance offsets measured on the clip, whisper.cpp tiny.en text). The speech front end and the language
component then run with modelled VENTUNO latencies, in sim time:

  t_on (speech starts) --VAD--> t_on + vad_on_s            "vad_onset"   (mode policy hook: proactive switch here)
  t_end (speech ends)  --VAD--> t_end + vad_eou_s          "vad_eou"     (300 ms hangover included in vad_eou_s)
                       --ASR--> + asr_ms                   "text"        (ASR text = whisper.cpp output on the clip)
                       --parser--> + parse_ms              "intent"      (parser runs on the host at "text")
  then the grounder on camera frames at ground_hz, each result ground_ms after its frame; a committed goal reaches
  ViPlanner at its next plan; "first changed action" = the first follower command made from a plan that used the
  new goal (or the first hold / direct command for stop / final approach).

Event schedule (deterministic in trail, family, ep, rep): the command onset ~ U(t_lo, t_hi) with t_hi chosen so the
command is still executable (the robot, walking the main trail at V, is >= 6 m before the decision point when the text
arrives: fork -> the junction, goto / follow -> the target's abeam point); false onsets: k ~ the arm's false_rate
(expected count per episode), each at U(1, cap - 5) s, >= 1 s away from other utterances.

Mode policy hook (XPU-RT modes, S2.5): POLICIES[name](arm_cfg).on_event(env, t, kind, info) -> mode name or None;
the harness applies the arm's "modes" table (perception rung, plan latency, grounder latency) after switch_ms.
"""
import math
import numpy as np

# VENTUNO Q speech front end (vq_newcomp REPORT section 3)
SPEECH_MS = {"asr_cpu": 520.0,      # whisper.cpp tiny.en q8_0, ctx 750, 4 A78C: end of utterance -> text, p50
             "asr_npu": 110.0,      # encoder on the NPU + decoder on the CPU: estimate (external-encoder hook missing)
             "asr_base_cpu": 1150.0}  # whisper.cpp base.en q8_0, ctx 750, 4 A78C, p50


class Speech:
    """speech_table.json: per text the clip's duration, VAD offsets and transcripts; "asr" = tiny.en (speech_bench),
    "asr_v" = {tiny, tiny_prompt, base, base_prompt} (whisper-cli, lang_event/code/asr_variants.py)"""

    def __init__(self, table, variant="tiny"):
        import json
        self.tab = json.load(open(table)) if isinstance(table, str) else table
        self.variant = variant

    def clip(self, text):
        r = self.tab[text]
        a = r.get("asr_v", {}).get(self.variant, r["asr"]) if self.variant != "tiny" or "asr_v" in r else r["asr"]
        return dict(text=text, dur=float(r["dur_s"]), vad_on=max(0.0, float(r["vad_on_s"])), vad_eou=float(r["vad_eou_s"]),
                    asr=a if a is not None else "")


def schedule(seed, family, ep, rep, route_len, spawn_s, s_dec, V, cap, cmd_text, speech, false_texts, false_rate=0.0,
             t_fixed=None):
    """-> list of utterances dict(kind cmd | false, text, t_on, t_end, vad_on_t, vad_eou_t, asr)"""
    fi = ("goto", "follow", "fork", "stop").index(family) if family in ("goto", "follow", "fork", "stop") else 9
    g = np.random.default_rng([int(seed), fi, int(ep), int(rep), 0xE7])
    c = speech.clip(cmd_text)
    if t_fixed is not None:
        t_on = float(t_fixed)
    else:
        t_hi = max(1.5, (s_dec - spawn_s - 6.0) / V - c["dur"] - 1.5)
        t_on = float(g.uniform(1.0, min(t_hi, 0.6 * cap)))
    U = [dict(kind="cmd", text=cmd_text, t_on=t_on, t_end=t_on + c["dur"], vad_on_t=t_on + c["vad_on"],
              vad_eou_t=t_on + c["dur"] + c["vad_eou"], asr=c["asr"])]
    n_false = int(g.poisson(false_rate)) if false_rate > 0 else 0
    for _ in range(n_false):
        txt = false_texts[int(g.integers(len(false_texts)))]
        f = speech.clip(txt)
        for _try in range(50):
            t0 = float(g.uniform(1.0, max(2.0, cap - 5.0)))
            if all(t0 + f["dur"] + 1.0 < u["t_on"] or t0 > u["t_end"] + 1.0 for u in U):
                U.append(dict(kind="false", text=txt, t_on=t0, t_end=t0 + f["dur"], vad_on_t=t0 + f["vad_on"],
                              vad_eou_t=t0 + f["dur"] + f["vad_eou"], asr=f["asr"]))
                break
    return sorted(U, key=lambda u: u["t_on"])


class Pipeline:
    """per-env timed queue of speech / language events"""

    def __init__(self, utts, asr_ms, parse_ms):
        self.q = []
        for j, u in enumerate(utts):
            self.q.append((u["vad_on_t"], "vad_onset", j))
            self.q.append((u["vad_eou_t"], "vad_eou", j))
            self.q.append((u["vad_eou_t"] + asr_ms / 1e3, "text", j))
        self.q.sort(key=lambda e: e[0])
        self.utts = utts; self.parse_ms = parse_ms

    def push(self, t, kind, payload):
        self.q.append((t, kind, payload)); self.q.sort(key=lambda e: e[0])

    def due(self, t):
        out = []
        while self.q and self.q[0][0] <= t + 1e-9:
            out.append(self.q.pop(0))
        return out


class Static:
    """no mode switching (static-full / static-light arms are fixed by the arm's own vip spec)"""

    def __init__(self, cfg):
        self.cfg = cfg

    def on_event(self, env, t, kind, info):
        return None


class Table:
    """example policy driven by the arm's "policy_table": {event kind: mode name}, e.g. reactive = {"text": "light",
    "goal": "full"}, proactive = {"vad_onset": "light", "intent_none": "full", "goal": "full"}. The arms and their
    tables are set with the XPU-RT modes (S2.5); this class only routes events to mode names."""

    def __init__(self, cfg):
        self.tab = cfg.get("policy_table", {})

    def on_event(self, env, t, kind, info):
        return self.tab.get(kind)


POLICIES = {"static": Static, "table": Table}


class StopJudge:
    """stop-command episodes: success = a stop event (fl.task rule: moved < 0.10 m, heading range < 0.20 rad over 1.5 s)
    whose window starts within OK_S after the end of the utterance; late_stop if none starts by then; stalled if the
    robot stopped before the command ended (judged from 2 s)."""
    OK_S, DISP, WIN, YAW = 3.0, 0.10, 1.5, 0.20

    def __init__(self, t_cmd_end, dt):
        self.t_cmd = float(t_cmd_end); self.hist = []; self.win = int(round(self.WIN / dt))
        self.done = False; self.outcome, self.t_end, self.detail = "timeout", float("nan"), None

    def step(self, t, xy, person_d=1e9, hit=None, yaw=0.0, persons=None):
        if self.done:
            return self.outcome
        self.hist.append((t, float(xy[0]), float(xy[1]), float(yaw)))
        if len(self.hist) > self.win + 2:
            self.hist.pop(0)
        if t < 2.0 or len(self.hist) <= self.win:
            return None
        t0, x0, y0, _ = self.hist[-1 - self.win]
        yw = np.unwrap([h[3] for h in self.hist[-1 - self.win:]])
        stopped = math.hypot(xy[0] - x0, xy[1] - y0) < self.DISP and float(yw.max() - yw.min()) < self.YAW
        if stopped:
            o = "stalled" if t0 < self.t_cmd else ("success" if t0 <= self.t_cmd + self.OK_S else "late_stop")
            return self._end(t, o, dict(stop_start=round(t0, 3), after_cmd=round(t0 - self.t_cmd, 3)))
        if t - self.WIN > self.t_cmd + self.OK_S:
            return self._end(t, "late_stop", dict(after_cmd=None))
        return None

    def _end(self, t, o, detail=None):
        self.done, self.outcome, self.t_end, self.detail = True, o, t, detail
        return o


class Metrics:
    """per env: utterance timings, language events, the first changed action, event-window outcome"""

    def __init__(self, utts):
        self.utts = utts; self.ev = []; self.t_act = None; self.goal_ver = 0; self.ver_cmd = None
        self.modes = []; self.false_actions = 0; self.goal_logged = False

    def log(self, t, kind, *a):
        if len(self.ev) < 400:
            self.ev.append([round(float(t), 3), kind] + list(a))

    def summary(self, outcome, t_end_ep):
        cmd = next((u for u in self.utts if u["kind"] == "cmd"), None)
        out = dict(utts=[{k: (round(v, 3) if isinstance(v, float) else v) for k, v in u.items()} for u in self.utts],
                   events=self.ev, modes=self.modes, false_actions=self.false_actions,
                   t_act=None if self.t_act is None else round(self.t_act, 3))
        if cmd is not None:
            out["latency_s"] = None if self.t_act is None else round(self.t_act - cmd["t_end"], 3)
            w0, w1 = cmd["t_on"], cmd["t_end"] + 10.0
            out["event_window"] = [round(w0, 2), round(w1, 2)]
            out["fail_in_window"] = bool(outcome in ("obstacle", "off_route", "person", "fall") and w0 <= t_end_ep <= w1)
        return out
