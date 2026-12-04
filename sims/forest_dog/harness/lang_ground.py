"""ground_models.py: referent grounders for the language component (phrase + RGB frame -> scored boxes).

Every grounder: G(name).ground(rgb_uint8_HxWx3, phrase) -> list of (score, [x0, y0, x1, y1]) in pixel coordinates,
best first (may be empty). `.forward_inputs(rgb, phrase)` gives one model forward for FLOP / latency counting.

Candidates (weights / licence):
  owlv2      google/owlv2-base-patch16-ensemble (Apache-2.0), 960 px, text-query detection
  owlvit     google/owlvit-base-patch32 (Apache-2.0), 768 px
  gdino      IDEA-Research/grounding-dino-tiny (Apache-2.0)
  florence   florence-community/Florence-2-base (MIT; transformers-native conversion of microsoft/Florence-2-base),
             <OPEN_VOCABULARY_DETECTION>: boxes without scores (score 1)
  clipseg    CIDAS/clipseg-rd64-refined (Apache-2.0; already the stack's semantics network), 352 px: the phrase as one
             more prompt; score = peak sigmoid, box = connected region >= 0.5 x peak around the peak
  clipcrop   openai/clip-vit-base-patch32 (MIT): sliding-window crops (3 scales) ranked by CLIP against the phrase and a
             fixed negative set (scene words + other colour / object phrases); score = softmax probability of the phrase
  smolvlm    HuggingFaceTB/SmolVLM-256M-Instruct (Apache-2.0): yes/no presence (P(yes)) + left / centre / right; the box
             is the image third (coarse bearing only)
"""
import os, math
import numpy as np
import torch

os.environ.setdefault("HF_HOME", os.path.join(os.environ.get("FD_DATA", "."), "hf"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
COLOURS = ["red", "blue", "yellow", "white", "orange"]
OBJS = ["flag", "signpost", "traffic cone", "crate", "tent", "backpack", "bench", "stone cairn"]
SCENE_NEG = ["a forest", "a dirt trail", "grass", "a tree trunk", "bushes", "a rock", "leaves", "the sky"]


class Base:
    name = "base"

    def to_pil(self, rgb):
        from PIL import Image
        return Image.fromarray(rgb)


class OWL(Base):
    def __init__(self, v2=True, thr=0.0):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor, OwlViTForObjectDetection, OwlViTProcessor
        if v2:
            rid = "google/owlv2-base-patch16-ensemble"; self.P = Owlv2Processor.from_pretrained(rid, use_fast=True)
            self.M = Owlv2ForObjectDetection.from_pretrained(rid).to(DEV).eval(); self.name = "owlv2"
        else:
            rid = "google/owlvit-base-patch32"; self.P = OwlViTProcessor.from_pretrained(rid, use_fast=True)
            self.M = OwlViTForObjectDetection.from_pretrained(rid).to(DEV).eval(); self.name = "owlvit"
        self.v2 = v2

    def inputs(self, rgb, phrase):
        return self.P(text=[[f"a photo of a {phrase}"]], images=self.to_pil(rgb), return_tensors="pt").to(DEV)

    @torch.no_grad()
    def ground(self, rgb, phrase):
        H, W = rgb.shape[:2]
        x = self.inputs(rgb, phrase)
        o = self.M(**x)
        logits = o.logits[0, :, 0].sigmoid().float().cpu().numpy()
        bx = o.pred_boxes[0].float().cpu().numpy()      # cx cy w h, normalised to the padded square
        S = max(H, W) if self.v2 else None
        out = []
        for j in np.argsort(-logits)[:5]:
            cx, cy, w, h = bx[j]
            if self.v2:
                b = [(cx - w / 2) * S, (cy - h / 2) * S, (cx + w / 2) * S, (cy + h / 2) * S]
            else:
                b = [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
            out.append((float(logits[j]), [float(v) for v in b]))
        return out


class GDino(Base):
    name = "gdino"

    def __init__(self):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        rid = "IDEA-Research/grounding-dino-tiny"
        self.P = AutoProcessor.from_pretrained(rid, use_fast=True); self.M = AutoModelForZeroShotObjectDetection.from_pretrained(rid).to(DEV).eval()

    def inputs(self, rgb, phrase):
        return self.P(images=self.to_pil(rgb), text=f"{phrase}.", return_tensors="pt").to(DEV)

    @torch.no_grad()
    def ground(self, rgb, phrase):
        H, W = rgb.shape[:2]
        x = self.inputs(rgb, phrase)
        o = self.M(**x)
        r = self.P.post_process_grounded_object_detection(o, x.input_ids, threshold=0.05, text_threshold=0.05, target_sizes=[(H, W)])[0]
        sc = r["scores"].float().cpu().numpy(); bx = r["boxes"].float().cpu().numpy()
        return [(float(sc[j]), [float(v) for v in bx[j]]) for j in np.argsort(-sc)[:5]]


class Florence(Base):
    name = "florence"

    def __init__(self):
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        rid = "florence-community/Florence-2-base"
        self.P = AutoProcessor.from_pretrained(rid)
        self.M = Florence2ForConditionalGeneration.from_pretrained(rid, torch_dtype=torch.float16).to(DEV).eval()
        self.task = "<OPEN_VOCABULARY_DETECTION>"

    def inputs(self, rgb, phrase):
        x = self.P(text=self.task + phrase, images=self.to_pil(rgb), return_tensors="pt").to(DEV)
        x["pixel_values"] = x["pixel_values"].half()
        return x

    @torch.no_grad()
    def ground(self, rgb, phrase):
        H, W = rgb.shape[:2]
        x = self.inputs(rgb, phrase)
        g = self.M.generate(**x, max_new_tokens=64, num_beams=1, do_sample=False)
        txt = self.P.batch_decode(g, skip_special_tokens=False)[0]
        r = self.P.post_process_generation(txt, task=self.task, image_size=(W, H))[self.task]
        bxs = r.get("bboxes", [])
        return [(1.0, [float(v) for v in b]) for b in bxs[:5]]


class CLIPSegG(Base):
    name = "clipseg"

    def __init__(self, k=1):
        from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
        rid = "CIDAS/clipseg-rd64-refined"
        self.P = CLIPSegProcessor.from_pretrained(rid, use_fast=True); self.M = CLIPSegForImageSegmentation.from_pretrained(rid).to(DEV).eval()
        self.k = k
        if k > 1:
            self.name = f"clipseg{k}"

    def inputs(self, rgb, phrase):
        return self.P(text=[phrase], images=[self.to_pil(rgb)], padding=True, return_tensors="pt").to(DEV)

    @torch.no_grad()
    def ground(self, rgb, phrase):
        """k = 1: the region around the global peak (>= 0.5 x peak); k > 1: up to k connected regions of the map
        above 0.5 x its peak and above 0.1, each scored by its own peak"""
        import cv2
        H, W = rgb.shape[:2]
        x = self.inputs(rgb, phrase)
        m = self.M(**x).logits.sigmoid().float().cpu().numpy().reshape(352, 352)
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
        pk = float(m.max())
        n, lab = cv2.connectedComponents((m >= max(0.5 * pk, 0.1 if self.k > 1 else 0.0)).astype(np.uint8))
        if self.k == 1:
            j = np.unravel_index(np.argmax(m), m.shape)
            ys, xs = np.nonzero(lab == lab[j])
            return [(pk, [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())])]
        out = []
        for c in range(1, n):
            ys, xs = np.nonzero(lab == c)
            out.append((float(m[ys, xs].max()), [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]))
        return sorted(out, key=lambda o: -o[0])[: self.k]


class ColourFiltered(Base):
    """any grounder + colour_check.filter_dets (boxes whose dominant basic colour differs from the phrase's are dropped)"""

    def __init__(self, base):
        self.B = base; self.name = base.name + "col"

    def inputs(self, rgb, phrase):
        return self.B.inputs(rgb, phrase)

    def ground(self, rgb, phrase):
        import colour_check as CC
        return CC.filter_dets(rgb, self.B.ground(rgb, phrase), phrase)


class CLIPCrop(Base):
    name = "clipcrop"

    def __init__(self):
        from transformers import CLIPModel, CLIPProcessor
        rid = "openai/clip-vit-base-patch32"
        self.P = CLIPProcessor.from_pretrained(rid, use_fast=True); self.M = CLIPModel.from_pretrained(rid).to(DEV).eval()
        self._tcache = {}

    def windows(self, H, W):
        out = []
        for s in (64, 112, 192):
            st = s // 2
            for y in range(int(0.25 * H), H - s + 1, st):
                for x in range(0, W - s + 1, st):
                    out.append((x, y, x + s, y + s))
        return out

    def texts(self, phrase):
        neg = [f"a photo of a {c} {o}" for c in COLOURS for o in OBJS] + [f"a photo of {s}" for s in SCENE_NEG]
        pos = f"a photo of a {phrase}"
        return [pos] + [t for t in neg if t != pos]

    @torch.no_grad()
    def temb(self, phrase):
        if phrase not in self._tcache:
            t = self.P(text=self.texts(phrase), return_tensors="pt", padding=True).to(DEV)
            e = self.M.get_text_features(**t); self._tcache[phrase] = e / e.norm(dim=-1, keepdim=True)
        return self._tcache[phrase]

    def inputs(self, rgb, phrase):
        H, W = rgb.shape[:2]
        crops = [self.to_pil(rgb[b[1]:b[3], b[0]:b[2]]) for b in self.windows(H, W)]
        return self.P(images=crops, return_tensors="pt").to(DEV)

    @torch.no_grad()
    def ground(self, rgb, phrase):
        H, W = rgb.shape[:2]; win = self.windows(H, W)
        x = self.inputs(rgb, phrase)
        ie = self.M.get_image_features(**x); ie = ie / ie.norm(dim=-1, keepdim=True)
        p = (100.0 * ie @ self.temb(phrase).T).softmax(-1)[:, 0].float().cpu().numpy()
        return [(float(p[j]), [float(v) for v in win[j]]) for j in np.argsort(-p)[:5]]


class SmolVLM(Base):
    def __init__(self, size="256M"):
        from transformers import AutoProcessor, AutoModelForImageTextToText
        rid = f"HuggingFaceTB/SmolVLM-{size}-Instruct"; self.name = f"smolvlm{size}"
        self.P = AutoProcessor.from_pretrained(rid)
        self.M = AutoModelForImageTextToText.from_pretrained(rid, torch_dtype=torch.bfloat16).to(DEV).eval()
        tok = self.P.tokenizer
        self.ids = {w: tok.encode(w, add_special_tokens=False)[0] for w in (" yes", " no", " left", " middle", " right", "Yes", "No", "Left", "Middle", "Right")}

    def _prompt(self, q):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
        return self.P.apply_chat_template(msgs, add_generation_prompt=True)

    def inputs(self, rgb, phrase):
        q = f"Is there a {phrase} in this image? Answer yes or no."
        return self.P(text=self._prompt(q), images=[self.to_pil(rgb)], return_tensors="pt").to(DEV)

    @torch.no_grad()
    def _next(self, rgb, q):
        x = self.P(text=self._prompt(q), images=[self.to_pil(rgb)], return_tensors="pt").to(DEV)
        return self.M(**x).logits[0, -1].float()

    @torch.no_grad()
    def ground(self, rgb, phrase):
        H, W = rgb.shape[:2]
        lg = self._next(rgb, f"Is there a {phrase} in this image? Answer yes or no.")
        py = torch.stack([lg[self.ids["Yes"]], lg[self.ids["No"]]]).softmax(0)[0].item()
        lg2 = self._next(rgb, f"Where is the {phrase} in the image: left, middle or right? Answer with one word.")
        k = int(torch.stack([lg2[self.ids[w]] for w in ("Left", "Middle", "Right")]).argmax())
        return [(py, [k * W / 3, 0.0, (k + 1) * W / 3, float(H)])]


GEN_COLOURS = ["red", "blue", "yellow", "white", "orange", "green", "black", "brown", "grey", "purple", "pink"]
GEN_OBJS = ["flag", "sign", "traffic cone", "box", "tent", "backpack", "bench", "pile of rocks", "person", "tree stump",
            "bucket", "chair", "barrel"]


def contrast_set(phrase, temb=None, sim_max=0.8, nouns=True):
    """alternatives for a referent phrase: the same noun in other generic colours, and generic objects (in the phrase's
    colour) whose text embedding is not a near-synonym of the phrase's noun (cosine < sim_max under temb)."""
    w = phrase.split()
    col = w[0] if w and w[0] in GEN_COLOURS else None
    noun = " ".join(w[1:]) if col else phrase
    alts = [f"{c} {noun}" for c in GEN_COLOURS if c != col] if col else []
    objs = [o for o in GEN_OBJS if o != noun] if (nouns or not col) else []
    if temb is not None and objs:
        e = temb([noun] + objs)
        sim = (e[1:] @ e[0]).tolist()
        objs = [o for o, v in zip(objs, sim) if v < sim_max]
    alts += [(f"{col} {o}" if col else o) for o in objs]
    return [phrase] + alts


class OWLC(OWL):
    """OWL with contrastive queries: a box counts for the phrase only if the phrase is its best query."""

    def __init__(self, v2=True, sim_max=0.6, nouns=True):
        super().__init__(v2)
        self.name += "c" if nouns else "cc"; self.sim_max = sim_max; self._cs = {}; self.nouns = nouns

    @torch.no_grad()
    def _temb(self, texts):
        t = self.P(text=texts, return_tensors="pt", padding=True).to(DEV)
        e = self.M.owlv2.get_text_features(**t) if self.v2 else self.M.owlvit.get_text_features(**t)
        return e / e.norm(dim=-1, keepdim=True)

    def queries(self, phrase):
        if phrase not in self._cs:
            self._cs[phrase] = contrast_set(phrase, self._temb, self.sim_max, self.nouns)
        return self._cs[phrase]

    def inputs(self, rgb, phrase):
        return self.P(text=[[f"a photo of a {q}" for q in self.queries(phrase)]], images=self.to_pil(rgb), return_tensors="pt").to(DEV)

    @torch.no_grad()
    def ground(self, rgb, phrase):
        H, W = rgb.shape[:2]
        o = self.M(**self.inputs(rgb, phrase))
        lg = o.logits[0].float()                                  # boxes x queries
        best = lg.argmax(1)
        sc = lg[:, 0].sigmoid().cpu().numpy(); ok = (best == 0).cpu().numpy()
        bx = o.pred_boxes[0].float().cpu().numpy(); S = max(H, W)
        out = []
        for j in np.argsort(-sc):
            if not ok[j]:
                continue
            cx, cy, w, h = bx[j]
            b = [(cx - w / 2) * S, (cy - h / 2) * S, (cx + w / 2) * S, (cy + h / 2) * S] if self.v2 else \
                [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
            out.append((float(sc[j]), [float(v) for v in b]))
            if len(out) == 5:
                break
        return out


class GDinoC(GDino):
    """Grounding DINO with contrastive phrases (contrast_set; synonym filter with the CLIP ViT-B/32 text encoder):
    a box counts for the phrase only if the phrase is its predicted label."""
    name = "gdinoc"

    def __init__(self, sim_max=0.6):
        super().__init__()
        from transformers import CLIPModel, CLIPTokenizer
        rid = "openai/clip-vit-base-patch32"
        self.CT = CLIPTokenizer.from_pretrained(rid); self.CM = CLIPModel.from_pretrained(rid).to(DEV).eval()
        self.sim_max = sim_max; self._cs = {}

    @torch.no_grad()
    def _temb(self, texts):
        t = self.CT(texts, return_tensors="pt", padding=True).to(DEV)
        e = self.CM.get_text_features(**t)
        return e / e.norm(dim=-1, keepdim=True)

    def queries(self, phrase):
        if phrase not in self._cs:
            self._cs[phrase] = contrast_set(phrase, self._temb, self.sim_max)
        return self._cs[phrase]

    def inputs(self, rgb, phrase):
        return self.P(images=self.to_pil(rgb), text=". ".join(self.queries(phrase)) + ".", return_tensors="pt").to(DEV)

    @torch.no_grad()
    def ground(self, rgb, phrase):
        H, W = rgb.shape[:2]
        x = self.inputs(rgb, phrase)
        o = self.M(**x)
        r = self.P.post_process_grounded_object_detection(o, x.input_ids, threshold=0.05, text_threshold=0.05, target_sizes=[(H, W)])[0]
        lab = r.get("text_labels", r.get("labels"))
        sc = r["scores"].float().cpu().numpy(); bx = r["boxes"].float().cpu().numpy()
        out = [(float(sc[j]), [float(v) for v in bx[j]]) for j in np.argsort(-sc) if str(lab[j]).strip() == phrase]
        return out[:5]


class Verified(Base):
    """detector proposals for the phrase (top-k) verified by CLIP ViT-B/32 on the box crop (+20 % context) against the
    contrast set (other colours of the noun, other generic objects): a box is kept only if the phrase wins."""

    def __init__(self, base, k=3, sim_max=0.6, nouns=True):
        from transformers import CLIPModel, CLIPProcessor
        self.B = base; self.k = k; self.name = base.name + ("v" if nouns else "vc"); self.sim_max = sim_max; self.nouns = nouns
        rid = "openai/clip-vit-base-patch32"
        self.CP = CLIPProcessor.from_pretrained(rid, use_fast=True); self.CM = CLIPModel.from_pretrained(rid).to(DEV).eval()
        self._cs = {}

    @torch.no_grad()
    def _temb(self, texts):
        t = self.CP(text=texts, return_tensors="pt", padding=True).to(DEV)
        e = self.CM.get_text_features(**t)
        return e / e.norm(dim=-1, keepdim=True)

    def texts(self, phrase):
        if phrase not in self._cs:
            q = contrast_set(phrase, self._temb, self.sim_max, self.nouns)
            self._cs[phrase] = (q, self._temb([f"a photo of a {x}" for x in q]))
        return self._cs[phrase]

    def inputs(self, rgb, phrase):
        return self.B.inputs(rgb, phrase)

    @torch.no_grad()
    def ground(self, rgb, phrase):
        H, W = rgb.shape[:2]
        props = self.B.ground(rgb, phrase)[: self.k]
        if not props:
            return []
        q, te = self.texts(phrase)
        crops = []
        for sc, b in props:
            x0, y0, x1, y1 = b; w, h = x1 - x0, y1 - y0
            x0, x1 = int(max(0, x0 - 0.2 * w)), int(min(W, x1 + 0.2 * w)); y0, y1 = int(max(0, y0 - 0.2 * h)), int(min(H, y1 + 0.2 * h))
            crops.append(self.to_pil(rgb[y0:max(y1, y0 + 2), x0:max(x1, x0 + 2)]))
        ie = self.CM.get_image_features(**self.CP(images=crops, return_tensors="pt").to(DEV))
        ie = ie / ie.norm(dim=-1, keepdim=True)
        pr = (100.0 * ie @ te.T).softmax(-1)
        win = pr.argmax(-1).cpu().numpy(); p0 = pr[:, 0].float().cpu().numpy()
        return [(float(props[j][0]), props[j][1]) for j in range(len(props)) if win[j] == 0]


def make(name):
    return {"owlv2": lambda: OWL(True), "owlvit": lambda: OWL(False), "gdino": GDino, "florence": Florence,
            "clipseg": CLIPSegG, "gdinoc": GDinoC, "gdinov": lambda: Verified(GDino()), "gdinovc": lambda: Verified(GDino(), nouns=False), "owlv2vc": lambda: Verified(OWL(True), nouns=False),
            "owlv2cc": lambda: OWLC(True, nouns=False),
            "clipseg3": lambda: CLIPSegG(3), "gdinocol": lambda: ColourFiltered(GDino()), "clipseg3col": lambda: ColourFiltered(CLIPSegG(3)), "owlv2v": lambda: Verified(OWL(True)), "owlv2c": lambda: OWLC(True), "owlvitc": lambda: OWLC(False), "clipcrop": CLIPCrop, "smolvlm256": lambda: SmolVLM("256M"),
            "smolvlm500": lambda: SmolVLM("500M")}[name]()
