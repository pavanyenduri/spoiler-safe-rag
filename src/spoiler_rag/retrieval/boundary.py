"""Boundary facts (decision D23): withheld facts revealed in the NEXT unit after the user's progress.

For a boundary fact the model asks "have you finished episode X?" (behavior 3) instead of
deflecting. This module never decides whether text may be shown; `is_allowed()` does. It only
proposes the progress that *would* unlock a fact, and checks that proposal with `is_allowed()`.
"""

from __future__ import annotations

from spoiler_rag.retrieval.spoiler_filter import (
    ChapterToEpisode,
    Chunk,
    UserProgress,
    first_episode,
    is_allowed,
)


def boundary_progress(
    chunk: Chunk, progress: UserProgress, chapter_to_episode: ChapterToEpisode
) -> UserProgress | None:
    """The progress one unit ahead that would unlock `chunk`, or None if it isn't a boundary fact.

    Prefers the episode timeline when both qualify (the anime is the more common medium).
    Returns None for allowed chunks, for users with no progress (D15: ask for progress
    instead), and for facts more than one unit ahead (deflect).
    """
    if is_allowed(chunk, progress, chapter_to_episode):
        return None
    candidates = []
    episode = first_episode(chunk, chapter_to_episode)
    if progress.episode is not None and episode == progress.episode + 1:
        candidates.append(UserProgress(episode=episode, chapter=progress.chapter))
    if progress.chapter is not None and chunk.first_chapter == progress.chapter + 1:
        candidates.append(UserProgress(episode=progress.episode, chapter=chunk.first_chapter))
    for candidate in candidates:
        if is_allowed(chunk, candidate, chapter_to_episode):
            return candidate
    return None
