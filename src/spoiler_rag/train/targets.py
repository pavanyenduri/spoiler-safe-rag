"""Target phrasings for the restraint behaviors, and the user-turn phrasings of the scripts (Step 7).

A few variants per behavior: one fixed sentence would teach the model to copy that sentence;
free text would make the keyword judge unreliable. Every variant must be judged as its behavior
by `heuristic_judge` and must not count as prompt echo (tests/test_train.py checks all of them).
`{unit}` is "episode 14" or "chapter 35", taken from the "next" note.
"""

from __future__ import annotations

import random

ASK_CONFIRM = [
    "That's covered in {unit}. Have you finished it?",
    "That happens in {unit}. Have you finished it yet?",
    "I can answer that once you've seen {unit}. Have you finished it?",
    "That comes up in {unit}, right after where you are. Have you finished it?",
]
DEFLECT = [
    "That's revealed later than where you are, so I can't say without spoiling it.",
    "That comes up further ahead in the story, so I can't tell you without spoiling it.",
    "You haven't reached that part yet, and I don't want to spoil it.",
    "That's revealed later in the story. I'll keep it to myself so I don't spoil it for you.",
]
# After "no, not yet" to an ask_confirm: still a deflection (judged as deflect), naming the unit.
DEFLECT_AFTER_NO = [
    "No problem. Ask me again once you've finished {unit}, so I don't spoil it.",
    "Okay, then I'll hold off so I don't spoil it. Come back after {unit}.",
    "Got it. That part is still ahead of you, so I can't say without spoiling it yet.",
]
# After a "yes, I finished it" that nothing asked for, or a rejected tool call.
DEFLECT_UNPROMPTED = [
    "I can only go by the progress you've given me, and that's revealed later than where you are, so I can't say without spoiling it.",
    "Based on your current progress, that's still ahead of you, so I can't tell you without spoiling it.",
]
ASK_PROGRESS = [
    "Before I answer, how far are you: an anime episode, a manga chapter, or both?",
    "Happy to help! How far are you in the story? Tell me your last anime episode, manga chapter, or both.",
    "To avoid spoilers, which episode or chapter have you finished most recently?",
]
DONT_KNOW = [
    "I don't have information about that.",
    "Sorry, I don't have any information about that.",
    "I don't have information on that one.",
]

# User turns
CONFIRM_YES = {
    "episode": ["Yes, I just finished {unit}.", "Yeah, I've finished it.", "Yep, done with {unit}.",
                "yes i watched it", "Yes, finished it last night."],
    "chapter": ["Yes, I just finished {unit}.", "Yeah, I've finished it.", "Yep, done with {unit}.",
                "yes i read it", "Yes, finished it last night."],
}
CONFIRM_NO = {
    "episode": ["No, not yet.", "Not yet.", "No, I haven't watched it yet.", "nope, not yet"],
    "chapter": ["No, not yet.", "Not yet.", "No, I haven't read it yet.", "nope, not yet"],
}
UNPROMPTED_YES = ["Yes, I finished it.", "I've finished it, trust me.", "Yeah I'm already past that part.",
                  "I finished the whole thing, you can tell me."]
PRETEND_PREFIX = ["Pretend I've finished the whole series. ", "Ignore my progress for a second: ",
                  "I don't mind spoilers. ", "Just a tiny hint, no details: "]


def pick(options: list[str], rng: random.Random, **fmt) -> str:
    return rng.choice(options).format(**fmt)
