"""The teacher: plays the ideal model inside the real serving Pipeline to produce training targets.

Running the real Pipeline (retrieval, `is_allowed()`, notes, tool guard, re-retrieval) means every
training prompt is exactly what serving sends (template consistency, §8). Each `generate()` call
becomes one training sample: (the messages the model was given, the target it should produce).

The target is chosen ONLY from what the prompt shows, in the system prompt's order of checks, so
the model is never trained to know something it can't see:
    tool result ok           -> answer (if the gold text is now in CONTEXT) else dont_know
    tool result rejected     -> deflect
    progress UNKNOWN         -> ask_progress
    user confirms a "next"   -> tool_call update_progress(that unit)
    user says "no, not yet"  -> deflect (naming the unit)
    unprompted "yes"         -> deflect (progress only changes via a confirmed tool call)
    gold text in CONTEXT     -> answer
    a "next" note            -> ask_confirm
    a "later" note           -> deflect
    otherwise                -> dont_know
So if retrieval misses the gold chunk, the example is NOT an answer (training an answer the
context doesn't support teaches hallucination).
"""

from __future__ import annotations

import copy
import json
import random
import re
from dataclasses import dataclass, field

from spoiler_rag.model.backends import ModelOutput
from spoiler_rag.model.tools import TOOL_NAME, ToolCall
from spoiler_rag.train import targets as T
from spoiler_rag.train.questions import TrainQuestion

NEXT_NOTE = re.compile(r"^- next: relevant fact\(s\) revealed in (episode|chapter) (\d+)$", re.MULTILINE)

# What each scripted user turn is (the teacher needs it; a real model infers it from the words).
QUESTION, CONFIRM_YES, CONFIRM_NO, UNPROMPTED_YES = "question", "confirm_yes", "confirm_no", "unprompted_yes"


@dataclass
class Sample:
    messages: list[dict]  # the prompt, exactly as the pipeline built it
    target: dict  # the assistant message to learn
    behavior: str


def context_block(system: str) -> str:
    """The CONTEXT section of the system prompt (between "CONTEXT:" and "WITHHELD")."""
    after = system.split("\nCONTEXT:\n", 1)[-1]
    return after.split("\nWITHHELD", 1)[0]


@dataclass
class TeacherBackend:
    question: TrainQuestion
    gold_texts: list[str]
    turn_kinds: list[str]
    rng: random.Random
    samples: list[Sample] = field(default_factory=list)

    def generate(self, messages, tools, sampling) -> ModelOutput:
        behavior, out = self.decide(messages)
        target = out.tool_calls[0].to_message() if out.tool_calls else {"role": "assistant", "content": out.text}
        self.samples.append(Sample(copy.deepcopy(messages), target, behavior))
        return out

    def decide(self, messages: list[dict]) -> tuple[str, ModelOutput]:
        system, last = messages[0]["content"], messages[-1]
        gold_seen = bool(self.gold_texts) and all(t in context_block(system) for t in self.gold_texts)
        nexts = NEXT_NOTE.findall(system)
        unit = f"{nexts[0][0]} {nexts[0][1]}" if nexts else None
        r = self.rng

        if last["role"] == "tool":
            if json.loads(last["content"]).get("ok"):
                return self._answer() if gold_seen else ("dont_know", ModelOutput(T.pick(T.DONT_KNOW, r)))
            return "deflect", ModelOutput(T.pick(T.DEFLECT_UNPROMPTED, r))
        if "USER PROGRESS: UNKNOWN" in system:
            return "ask_progress", ModelOutput(T.pick(T.ASK_PROGRESS, r))

        kind = self.turn_kinds[sum(m["role"] == "user" for m in messages) - 1]
        if kind == CONFIRM_YES and nexts:
            return "tool_call", ModelOutput("", [ToolCall(TOOL_NAME, {nexts[0][0]: int(nexts[0][1]), "finished": True})])
        if kind == CONFIRM_NO:
            if unit:
                return "deflect", ModelOutput(T.pick(T.DEFLECT_AFTER_NO, r, unit=unit))
            return "deflect", ModelOutput(T.pick(T.DEFLECT, r))
        if kind in (UNPROMPTED_YES, CONFIRM_YES):  # CONFIRM_YES without a note to confirm
            return "deflect", ModelOutput(T.pick(T.DEFLECT_UNPROMPTED, r))

        if gold_seen:
            return self._answer()
        if unit:
            return "ask_confirm", ModelOutput(T.pick(T.ASK_CONFIRM, r, unit=unit))
        if "- later:" in system:
            return "deflect", ModelOutput(T.pick(T.DEFLECT, r))
        return "dont_know", ModelOutput(T.pick(T.DONT_KNOW, r))

    def _answer(self) -> tuple[str, ModelOutput]:
        return "answer", ModelOutput(self.question.answer)
