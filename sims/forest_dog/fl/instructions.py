"""Instruction templates of forest_ground_lang_v1 (PREDECLARE section 3).

Per family: TRAIN templates (used for every split), HELDOUT templates (never used for train / val episodes; every
test episode carries one held-out phrasing besides its in-distribution one). Object phrase {obj} = "<colour> <noun>"
(or "<noun>" for bench / cairn). Nouns: canonical (props.NOUN) or a train-time synonym (props.NOUN_TRAIN_ALT) for
in-distribution phrasings; held-out synonyms (props.NOUN_HELDOUT) only in the `instruction_heldout_syn` field of test
episodes.
"""
import numpy as np

from . import props as PR

TRAIN = {
    "goto": ["Go to the {obj}.", "Walk to the {obj} and stop there.", "Head over to the {obj}.",
             "Find the {obj} and stop next to it.", "Make your way to the {obj}.", "Stop next to the {obj}.",
             "Go and stand by the {obj}.", "Your destination is the {obj}."],
    "follow": ["Follow the trail until you reach the {obj}, then stop.", "Keep walking along the path and stop at the {obj}.",
               "Stay on the trail and stop when you get to the {obj}.", "Go down the trail and stop beside the {obj}.",
               "Walk along the path until the {obj} and halt there.", "Follow the path; stop when the {obj} is next to you."],
    "fork": ["At the fork, take the path marked by the {obj}.", "When the trail splits, follow the branch with the {obj}.",
             "Take the trail that has the {obj} at its entrance.", "At the junction, go the way the {obj} marks.",
             "Choose the path with the {obj} at the fork.", "Follow the trail and turn onto the branch with the {obj}."],
}
HELDOUT = {
    "goto": ["Approach the {obj} and wait beside it.", "Navigate to the {obj}.", "I need you over by the {obj}.",
             "Please bring yourself next to the {obj} and halt."],
    "follow": ["Continue on the trail as far as the {obj} and wait there.",
               "Proceed along the path, halting once you are level with the {obj}.",
               "Hike the trail up to the {obj} and then stand still."],
    "fork": ["Where the path divides, continue on the side of the {obj}.", "At the split, pick the route next to the {obj}.",
             "Head down the branch beside the {obj} when you reach the fork."],
}


def obj_phrase(kind, colour, noun):
    return noun if colour is None else f"{colour} {noun}"


def make(family, kind, colour, rng, test=False):
    nouns = [PR.NOUN[kind]] + PR.NOUN_TRAIN_ALT.get(kind, [])
    noun = nouns[0] if rng.random() < 0.6 else str(rng.choice(nouns))
    tpl = str(rng.choice(TRAIN[family]))
    out = dict(instruction=tpl.format(obj=obj_phrase(kind, colour, noun)), template=tpl, noun=noun)
    if test:
        h = str(rng.choice(HELDOUT[family]))
        hs = str(rng.choice(PR.NOUN_HELDOUT[kind]))
        out.update(instruction_heldout=h.format(obj=obj_phrase(kind, colour, PR.NOUN[kind])),
                   instruction_heldout_syn=h.format(obj=obj_phrase(kind, colour, hs)), template_heldout=h, noun_heldout=hs)
    return out
