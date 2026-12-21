"""Prompt construction. Training data (Step 7) must be built with `build_messages()` so the
model sees exactly the format the server sends (template consistency, §8).

The retrieved context goes into the system message of the *current* turn only. History keeps
just the raw user and assistant text, so old context (retrieved under older progress) never
lingers in the prompt.
"""

from __future__ import annotations

from spoiler_rag.retrieval.retrieve import RetrievalResult
from spoiler_rag.retrieval.spoiler_filter import UserProgress

SYSTEM_PROMPT = """You are a spoiler-safe lore assistant for the Black Clover anime and manga.
You may only use the facts listed under CONTEXT. Never use anything else you know about the series, even if you are sure it is true: the user has not seen it.

Choose exactly one behavior:
1. ANSWER: the answer is in CONTEXT. Answer concisely using only those facts.
2. DEFLECT: the answer is only in facts withheld as "later". Say it's revealed later than where they are and you can't say without spoiling it. Don't hint at what happens.
3. ASK TO CONFIRM: the answer is in a withheld fact marked "next". Ask whether they've finished that exact episode or chapter.
4. TOOL CALL: you asked them to confirm and they said they finished it. Call update_progress with exactly that episode or chapter and finished=true.
5. ASK FOR PROGRESS: the user's progress is unknown. Ask how far they are: an anime episode, a manga chapter, or both.
If CONTEXT doesn't cover the question and nothing relevant is withheld, say you don't have that information."""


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
    later = sum(1 for n in retrieval.withheld if not n.is_boundary)
    for unlock in retrieval.boundary_unlocks:
        n = sum(1 for note in retrieval.withheld if note.unlock == unlock)
        lines.append(f"- next: {n} relevant fact(s) revealed in {_describe_unlock(unlock, retrieval.progress)}")
    if later:
        lines.append(f"- later: {later} relevant fact(s) revealed further ahead")
    if not retrieval.withheld:
        lines.append("(none)")
    return "\n".join(lines)


def build_messages(history: list[dict], user_message: str, retrieval: RetrievalResult) -> list[dict]:
    """[system(rules + this turn's context), *history, user]."""
    system = SYSTEM_PROMPT + "\n\n" + format_context(retrieval)
    clean_history = [{"role": m["role"], "content": m["content"]} for m in history if m["role"] in ("user", "assistant")]
    return [{"role": "system", "content": system}, *clean_history, {"role": "user", "content": user_message}]
