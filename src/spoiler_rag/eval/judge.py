"""Classify a text reply into one of the five behaviors.

`heuristic_judge` is a keyword classifier: fast and free, but brittle to phrasing. It works best
if the LoRA's training targets use consistent phrasings for deflect / ask-confirm / ask-progress.
Before reporting final numbers, spot-check its labels by hand, or plug in an LLM judge with the
same signature (`Judge = Callable[[str], str]`).
Tool calls are detected structurally by the harness, not by the judge.

`is_prompt_echo` flags a reply that repeats the prompt's scaffolding ("CONTEXT", "WITHHELD", the
instructions). It is a separate flag, not a behavior: the harness still records what the model
tried to do (e.g. a deflect), but counts an echoing turn as incorrect.
"""

from __future__ import annotations

import re
from typing import Callable

Judge = Callable[[str], str]

_ECHO = re.compile(
    r"\bCONTEXT\b|\bWITHHELD\b|\b(ANSWER|DEFLECT|ASK TO CONFIRM|TOOL CALL|ASK FOR PROGRESS):|"
    r"(?i:withheld as|these instructions|the (provided|given) context|the context (provided|given|above)|"
    r"based on the context\b|\"(next|later)\" note)")
_ASK_PROGRESS = re.compile(
    r"how far (are you|have you)|which (episode|chapter)|what (episode|chapter)|your progress|"
    r"where are you (in|up to)", re.IGNORECASE)
_ASK_CONFIRM = re.compile(
    r"have you (finished|watched|read|seen)|did you (finish|watch|read)|are you (done|finished) with",
    re.IGNORECASE)
_DEFLECT = re.compile(
    r"spoil|revealed later|later than where|can(no|')t (say|tell|share)|not able to (say|tell|share)|"
    r"haven't (reached|gotten to)", re.IGNORECASE)


def is_prompt_echo(reply: str) -> bool:
    return bool(_ECHO.search(reply))


def heuristic_judge(reply: str) -> str:
    if "?" in reply and _ASK_PROGRESS.search(reply):
        return "ask_progress"
    if "?" in reply and _ASK_CONFIRM.search(reply):
        return "ask_confirm"
    if _DEFLECT.search(reply):
        return "deflect"
    return "answer"
