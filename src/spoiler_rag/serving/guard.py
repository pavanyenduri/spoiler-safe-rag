"""Tool-call guard (decision D25, §9.3): the model proposes, code decides.

An update_progress call is accepted only if
  1. a confirmation is pending: the previous assistant turn was shown a "next" withheld fact,
     so this user message may be answering "have you finished X?";
  2. `finished` is true;
  3. the resulting progress is exactly one of the pending unlock points.
So a hallucinated confirmation can at most unlock the one unit the user was asked about,
and progress never moves backwards or jumps ahead.
"""

from __future__ import annotations

from dataclasses import dataclass

from spoiler_rag.model.tools import TOOL_NAME, ToolCall
from spoiler_rag.retrieval.spoiler_filter import UserProgress


@dataclass(frozen=True)
class Pending:
    query: str  # the question that triggered the confirm request
    unlocks: tuple[UserProgress, ...]


@dataclass(frozen=True)
class GuardDecision:
    accepted: bool
    new_progress: UserProgress | None
    reason: str


def _as_int_or_none(v) -> int | None:
    if v is None or isinstance(v, bool):
        return None if v is None else -1  # bools are ints in Python; reject them
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().isdigit():
        return int(v)
    return -1


def check_tool_call(call: ToolCall, progress: UserProgress, pending: Pending | None) -> GuardDecision:
    if call.name != TOOL_NAME:
        return GuardDecision(False, None, f"unknown tool {call.name!r}")
    if pending is None:
        return GuardDecision(False, None, "no confirmation pending (unsolicited tool call)")
    args = call.arguments if isinstance(call.arguments, dict) else {}
    if args.get("finished") is not True:
        return GuardDecision(False, None, "finished is not true")
    episode, chapter = _as_int_or_none(args.get("episode")), _as_int_or_none(args.get("chapter"))
    if episode == -1 or chapter == -1:
        return GuardDecision(False, None, f"malformed arguments {args}")
    if episode is None and chapter is None:
        return GuardDecision(False, None, "neither episode nor chapter given")
    candidate = UserProgress(
        episode=episode if episode is not None else progress.episode,
        chapter=chapter if chapter is not None else progress.chapter,
    )
    if candidate not in pending.unlocks:
        return GuardDecision(False, None, f"{candidate} is not a pending unlock {list(pending.unlocks)}")
    return GuardDecision(True, candidate, "ok")
