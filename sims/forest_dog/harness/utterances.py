"""utterances.py: non-forest-template utterances for the event harness and the parser test.

STOP: immediate stop commands. NONE: speech that is not a command to the robot (false voice onsets); some mention
scene objects on purpose ("that red tent looks nice"), so a keyword parser cannot pass them by vocabulary alone.
Neither list overlaps the parser's few-shot examples (lang_parse.FEW).
"""
STOP = ["Stop.", "Stop right there.", "Halt.", "Wait here.", "Freeze.", "Hold it, stop moving.", "Stop walking.",
        "Okay, stop now."]
NONE = ["What a beautiful day.", "I think it might rain later.", "Did you hear that bird?", "Let me check the map for a second.",
        "Hey, how is it going?", "The trees are really tall here.", "I'm getting a bit hungry.", "Look at those clouds.",
        "That red tent looks nice.", "Somebody left a blue backpack out here.", "I love walking on this trail.",
        "Can you believe how quiet it is?", "My phone battery is almost dead.", "There is a yellow flag over there.",
        "We should come back here in the summer.", "Hmm, where did I put my keys?"]
