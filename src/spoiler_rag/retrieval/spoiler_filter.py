"""Spoiler cutoff rules: is a lore chunk safe to show, given the user's progress?

Progress semantics: `episode` / `chapter` are the LAST ONE THE USER HAS FINISHED.
Boundary confirmation ("have you finished episode 60?") is handled by the model via
the update_progress tool call; this module only applies the current, confirmed progress.

Tagging strategy (hybrid):
  - Canon chunks are hand-tagged with `first_chapter`. Their episode is computed from
    a chapter -> episode map that points to the LAST episode adapting that chapter
    (conservative: errors over-block instead of spoiling).
  - `episode_override` fixes known exceptions: an exact episode for split chapters,
    or CUT for content the anime never adapted.
  - Filler (anime-original) chunks have `first_chapter=None` and their episode
    hand-tagged in `episode_override`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CUT: Literal["CUT"] = "CUT"

# Maps each chapter number to the last anime episode that adapts it.
# Chapters missing from the map were never animated (manga-only).
ChapterToEpisode = dict[int, int]


@dataclass(frozen=True)
class Chunk:
    text: str
    source_page: str  # URL + revision id
    first_chapter: int | None  # unset for anime-original (filler) chunks
    episode_override: int | Literal["CUT"] | None = None

    @property
    def is_filler(self) -> bool:
        return self.first_chapter is None


@dataclass(frozen=True)
class UserProgress:
    episode: int | None = None  # None = doesn't watch the anime
    chapter: int | None = None  # None = doesn't read the manga


def first_episode(chunk: Chunk, chapter_to_episode: ChapterToEpisode) -> int | None:
    """Episode where this chunk is first revealed, or None if never animated."""
    if chunk.episode_override == CUT:
        return None
    if isinstance(chunk.episode_override, int):
        return chunk.episode_override
    if chunk.first_chapter is None:
        return None  # filler without an episode tag: treat as unknown
    return chapter_to_episode.get(chunk.first_chapter)


def is_allowed(
    chunk: Chunk, progress: UserProgress, chapter_to_episode: ChapterToEpisode
) -> bool:
    """True if the user has already seen this chunk's fact on either timeline.

    Edge cases:
      - Filler is allowed for manga-only readers (it can't spoil the main plot).
        Users who also watch the anime get the episode cutoff for filler, since
        filler arcs have their own twists and they will likely watch them.
      - A user with no progress on either timeline is allowed nothing; the model
        should ask for their progress instead.
    """
    seen_in_manga = progress.chapter is not None and (
        (chunk.first_chapter is None and progress.episode is None)  # filler: manga-only readers
        or (chunk.first_chapter is not None and chunk.first_chapter <= progress.chapter)
    )

    episode = first_episode(chunk, chapter_to_episode)
    seen_in_anime = (
        progress.episode is not None
        and episode is not None  # None = never animated (manga-only or CUT)
        and episode <= progress.episode
    )

    return seen_in_manga or seen_in_anime
