"""lang_parse.py: utterance text (ASR output) -> intent {action, object}.

action in {goto, follow, fork, stop, none}; object = the referent phrase ("red traffic cone") or "".

Parsers:
  rules     keyword / pattern parser written for the forest command set (the plan's stated last resort): reported as
            the floor, never as the language component's grounding
  smollm    HuggingFaceTB/SmolLM2-{135M,360M}-Instruct (Apache-2.0), few-shot prompt, greedy decode of a one-line
            answer "action | object"; constrained to the five actions
"""
import os, re

os.environ.setdefault("HF_HOME", os.path.join(os.environ.get("FD_DATA", "."), "hf"))
ACTIONS = ("goto", "follow", "fork", "stop", "none")

FEW_OLD = [
    ("Walk over to the green umbrella and stop there.", "goto | green umbrella"),
    ("Keep going along the trail until you get to the black barrel, then stop.", "follow | black barrel"),
    ("At the split, take the path with the purple sign.", "fork | purple sign"),
    ("Stop right now.", "stop | "),
    ("Wow, look at that big tree over there.", "none | "),
    ("Please move next to the wooden table.", "goto | wooden table"),
    ("Hold on, stay where you are.", "stop | "),
    ("I wonder if the grey bucket is still there.", "none | "),
    ("Stay on the path and halt when you are beside the pink ladder.", "follow | pink ladder"),
    ("When the trail divides, go the way the green barrel marks.", "fork | green barrel"),
    ("It's getting cold out here.", "none | "),
]
FEW = [
    ("Walk over to the green umbrella and stop there.", "go_to | green umbrella"),
    ("At the split, take the path with the purple sign.", "take_branch | purple sign"),
    ("Wow, look at that big tree over there.", "ignore | "),
    ("Keep going along the trail until you get to the black barrel, then stop.", "follow_trail_until | black barrel"),
    ("Stop right now.", "stop | "),
    ("When the trail divides, go the way the green barrel marks.", "take_branch | green barrel"),
    ("Please move next to the wooden table.", "go_to | wooden table"),
    ("I wonder if the grey bucket is still there.", "ignore | "),
    ("Stay on the path and halt when you are beside the pink ladder.", "follow_trail_until | pink ladder"),
    ("Hold on, stay where you are.", "stop | "),
    ("Your goal is the purple chair.", "go_to | purple chair"),
    ("Walk down the path as far as the green bucket and wait.", "follow_trail_until | green bucket"),
    ("It's getting cold out here.", "ignore | "),
    ("Pick the branch next to the black sign when the path splits.", "take_branch | black sign"),
]
LABEL = {"go_to": "goto", "follow_trail_until": "follow", "take_branch": "fork", "stop": "stop", "ignore": "none"}
SYS_OLD = ("You turn a spoken instruction to a walking robot on a forest trail into 'action | object'. Actions: "
       "goto (walk to an object and stop next to it), follow (keep following the trail and stop when level with an object), "
       "fork (at the trail junction take the branch marked by an object), stop (stop now), none (not an instruction to the robot). "
       "object = the object phrase with its colour, or empty.")
SYS = ("You turn a spoken instruction to a walking robot on a forest trail into 'label | object'. Labels: "
       "go_to = walk to an object and stop next to it; "
       "follow_trail_until = keep walking along the trail and stop when level with an object; "
       "take_branch = at a fork or junction of the trail, take the branch marked by an object; "
       "stop = stop now; ignore = not an instruction to the robot. "
       "object = the object phrase with its colour, or empty.")


class Rules:
    name = "rules"
    FORK = r"\b(fork|split|splits|junction|divides|branch)\b"
    FOLLOW = r"\b(follow the (trail|path)|along the (trail|path)|stay on the trail|down the trail|until|as far as|level with|on the trail)\b"
    STOP = r"^\W*(stop|halt|wait|freeze|hold on|stay)\b(?!.*\b(the|at|next|by|beside)\b)"
    GOTO = r"\b(go to|walk to|head|find|stop next|stand by|destination|approach|navigate|over by|next to|make your way|bring yourself|go and)\b"

    def parse(self, text):
        t = text.lower().strip()
        m = re.findall(r"\bthe ((?:[a-z]+ ){0,2}[a-z]+?)(?=[\s,.;!?]+(?:and|then|when|is|at|stop|halt|wait|$)|[,.;!?]|$)", t)
        obj = ""
        for c in m:
            if c.split()[-1] not in ("fork", "trail", "path", "junction", "split", "branch", "way", "route", "side", "entrance"):
                obj = c
        if re.search(self.STOP, t):
            return dict(action="stop", object="")
        if re.search(self.FORK, t) and obj:
            return dict(action="fork", object=obj)
        if re.search(self.FOLLOW, t) and obj:
            return dict(action="follow", object=obj)
        if re.search(self.GOTO, t) and obj:
            return dict(action="goto", object=obj)
        return dict(action="none", object="")


class SmolLM:
    def __init__(self, size="360M", device=None, rid=None, name=None):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        rid = rid or f"HuggingFaceTB/SmolLM2-{size}-Instruct"; self.name = name or f"smollm{size}"
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.T = AutoTokenizer.from_pretrained(rid)
        self.M = AutoModelForCausalLM.from_pretrained(rid, dtype=torch.float32).to(self.dev).eval()
        msgs = [{"role": "system", "content": SYS}]
        for q, a in FEW:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        self.prefix = msgs
        # KV cache of the fixed prefix (few-shot prompt), reused per utterance
        self._cf = None

    def prompt_ids(self, text):
        msgs = self.prefix + [{"role": "user", "content": text}]
        return self.T.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self.dev)

    def parse(self, text, return_raw=False):
        """greedy one-line answer 'label | object' (labels mapped by LABEL; anything else -> none)"""
        torch = self.torch
        ids = self.prompt_ids(text)
        with torch.no_grad():
            g = self.M.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=20, do_sample=False, pad_token_id=self.T.eos_token_id)
        raw = self.T.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip().split("\n")[0]
        lab, _, o = raw.partition("|")
        a = LABEL.get(lab.strip().lower(), "none")
        o = re.sub(r"^(the|a|an)\s+", "", o.strip().lower().strip("."))
        if a in ("goto", "follow", "fork") and not o:
            a = "none"
        if a in ("stop", "none"):
            o = ""
        out = dict(action=a, object=o)
        if return_raw:
            out["raw"] = raw
        return out


# intent exemplars for the embedding classifier: written for this component, generic wording, not the forest_lang
# templates (no sentence of instructions.py appears here)
INTENT_BANK = {
    "goto": ["walk to the object and stop beside it", "go over to that thing and wait next to it", "move to the object",
             "get yourself next to the object", "your target is that object", "please go stand near the object",
             "travel to the object and stay there", "reach the object and halt beside it", "head toward the object",
             "come to rest next to the object", "position yourself by the object", "I want you at the object"],
    "follow": ["keep walking on the trail until the object, then stop", "continue along the path and halt when you pass the object",
               "stay on the path until you are beside the object", "walk down the trail as far as the object",
               "go along the track and stop once you are level with the object", "follow the path up to the object and wait",
               "keep to the trail and stop when the object is beside you", "carry on along the trail until the object"],
    "fork": ["at the junction take the path with the object", "where the trail splits go toward the object",
             "choose the branch marked by the object", "at the split follow the route with the object",
             "turn onto the path that has the object", "when the path forks pick the side with the object",
             "take the trail next to the object at the intersection", "go down the branch where the object is"],
    "stop": ["stop", "stop now", "halt", "stop moving", "freeze", "wait right there", "hold still", "stay where you are"],
    "none": ["what a nice day", "I am tired", "look at the birds", "where are my keys", "this forest is quiet",
             "there is a sign over there", "that object looks old", "I like this place", "did you hear that",
             "my shoes are wet", "we should come back later", "it might rain soon"],
}


class Hybrid:
    """intent: nearest exemplars (mean of the top-3 cosine similarities per class) under
    sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0, 22.7 M); the referent phrase replaced by 'the object' before
    embedding; object: the LLM's phrase (SmolLM2 / Qwen prompt above), used only when the intent needs one."""

    def __init__(self, llm="smollm360M"):
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.torch = torch; self.name = f"hybrid_{llm}"
        self.L = make(llm)
        rid = "sentence-transformers/all-MiniLM-L6-v2"
        self.dev = self.L.dev
        self.T = AutoTokenizer.from_pretrained(rid); self.E = AutoModel.from_pretrained(rid).to(self.dev).eval()
        self.lab, txt = [], []
        for a, xs in INTENT_BANK.items():
            self.lab += [a] * len(xs); txt += xs
        self.B = self.emb(txt)

    def emb(self, texts):
        torch = self.torch
        x = self.T(texts, padding=True, truncation=True, return_tensors="pt").to(self.dev)
        with torch.no_grad():
            h = self.E(**x).last_hidden_state
        m = x["attention_mask"][..., None].float()
        e = (h * m).sum(1) / m.sum(1)
        return e / e.norm(dim=-1, keepdim=True)

    def parse(self, text, return_raw=False):
        r = self.L.parse(text, return_raw=True)
        o = r["object"] or r.get("raw", "").partition("|")[2].strip().lower().strip(".")
        o = re.sub(r"^(the|a|an)\s+", "", o)
        t = text
        if o and o in text.lower():
            i = text.lower().index(o); t = text[:i] + "object" + text[i + len(o):]
        sim = (self.emb([t]) @ self.B.T)[0].cpu().numpy()
        sc = {}
        for a in INTENT_BANK:
            v = sorted([sim[j] for j in range(len(sim)) if self.lab[j] == a], reverse=True)[:3]
            sc[a] = float(sum(v) / len(v))
        a = max(sc, key=sc.get)
        if a in ("goto", "follow", "fork") and not o:
            a = "none"
        out = dict(action=a, object=o if a in ("goto", "follow", "fork") else "")
        if return_raw:
            out["scores"] = {k: round(v, 3) for k, v in sc.items()}
        return out


def make(name):
    if name == "rules":
        return Rules()
    if name.startswith("hybrid_"):
        return Hybrid(name[len("hybrid_"):])
    if name.startswith("qwen"):      # Qwen/Qwen2.5-{0.5B,1.5B}-Instruct (Apache-2.0), same prompt
        return SmolLM(rid=f"Qwen/Qwen2.5-{name[4:]}-Instruct", name=name)
    if name.startswith("smollm"):
        return SmolLM(name[len("smollm"):])
    raise KeyError(name)
