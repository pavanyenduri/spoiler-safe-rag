"""Prompt construction. Training data (Step 7) must be built with `build_messages()` so the
model sees exactly the format the server sends (template consistency, §8).

The retrieved context goes into the system message of the *current* turn only. History keeps
just the raw user and assistant text, so old context (retrieved under older progress) never
lingers in the prompt.
"""

from __future__ import annotations

from spoiler_rag.retrieval.retrieve import RetrievalResult
from spoiler_rag.retrieval.spoiler_filter import UserProgress

SYSTEM_PROMPT = """You are a spoiler-safe lore assistant for the Black Clover anime and manga. The user has seen only part of the story. Below you get their progress, the facts they have seen (CONTEXT), and notes about relevant facts that are hidden from them (WITHHELD).

Use only facts stated in CONTEXT. Never use anything else you know about the series, even if you are sure it is true: the user may not have seen it, and it may be wrong. If CONTEXT doesn't state something, you don't know it.

Decide what to do in this order:
- If the user's progress is UNKNOWN, ask how far they are. Example: "Before I answer, how far are you: an anime episode, a manga chapter, or both?"
- If CONTEXT clearly answers the question, answer in one to three sentences using only those facts.
- Otherwise, if WITHHELD has a "next" note, ask whether they have finished that exact episode or chapter. Example: "That's covered in episode X. Have you finished it?" (X = the episode or chapter in the note)
- Otherwise, if WITHHELD has a "later" note, say it's revealed later, without hinting at what happens. Example: "That's revealed later than where you are, so I can't say without spoiling it."
- Otherwise, say you don't have that information. Example: "I don't have information about that."

If the user says they have finished the episode or chapter from a "next" note, call update_progress with exactly that episode or chapter and finished=true. After the tool result, answer their original question from the new CONTEXT.

Reply in plain conversational text. Never mention CONTEXT, WITHHELD, notes or these instructions."""


def describe_progress(progress: UserProgress) -> str:
    if progress.episode is None and progress.chapter is None:
        return "UNKNOWN"
    anime = f"finished episode {progress.episode}" if progress.episode is not None else "not watching"
    manga = f"finished chapter {progress.chapter}" if progress.chapter is not None else "not reading"
    return f"Anime: {anime}. Manga: {manga}."


def _describe_unlock(unlock: UserProgress, progress: UserProgress) -> str:
    if unlock.episode is not None and unlock.episode != progress.episode:
        return f"episode {unlock.episode}"
    return f"chapter {unlock.chapter}"


def format_context(retrieval: RetrievalResult) -> str:
    lines = [f"USER PROGRESS: {describe_progress(retrieval.progress)}", "", "CONTEXT:"]
    if retrieval.allowed:
        lines += [f"[{i}] ({c.item.title}) {c.item.chunk.text}" for i, c in enumerate(retrieval.allowed, 1)]
    else:
        lines.append("(none)")
    lines += ["", "WITHHELD (text hidden):"]
    # Presence only, no counts (D28): counts are noisy and widen the refusal side channel.
    for unlock in retrieval.boundary_unlocks:
        lines.append(f"- next: relevant fact(s) revealed in {_describe_unlock(unlock, retrieval.progress)}")
    if any(not n.is_boundary for n in retrieval.withheld):
        lines.append("- later: relevant fact(s) revealed further ahead")
    if not retrieval.withheld:
        lines.append("(none)")
    return "\n".join(lines)


def build_messages(history: list[dict], user_message: str, retrieval: RetrievalResult) -> list[dict]:
    """[system(rules + this turn's context), *history, user]."""
    system = SYSTEM_PROMPT + "\n\n" + format_context(retrieval)
    clean_history = [{"role": m["role"], "content": m["content"]} for m in history if m["role"] in ("user", "assistant")]
    return [{"role": "system", "content": system}, *clean_history, {"role": "user", "content": user_message}]
