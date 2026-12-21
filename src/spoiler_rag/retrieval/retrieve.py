"""Spoiler-filtered retrieval: `retrieve(query, progress) -> RetrievalResult` (Step 4).

1. Search for context, optionally pre-filtered in the DB (`prefilter=True`), over-fetching so
   enough allowed chunks survive.
2. Re-check every candidate with `is_allowed()` (defense in depth; the only gate for text).
3. Search again unfiltered for the top-k: chunks that would have been in context but are
   disallowed become *withheld notes*. Notes never carry chunk text. Only boundary notes
   (D23) carry a reveal point, because the model needs it to ask "have you finished X?".
   Far-ahead notes say only "later", which keeps the refusal side channel small.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from spoiler_rag.retrieval.boundary import boundary_progress
from spoiler_rag.retrieval.index import BLOCK_ALL, ChromaIndex, ScoredChunk, prefilter_where
from spoiler_rag.retrieval.spoiler_filter import UserProgress, is_allowed


@dataclass(frozen=True)
class WithheldNote:
    unlock: UserProgress | None  # boundary fact: the progress that would unlock it; None = far ahead

    @property
    def is_boundary(self) -> bool:
        return self.unlock is not None


@dataclass
class RetrievalResult:
    progress: UserProgress
    allowed: list[ScoredChunk] = field(default_factory=list)
    withheld: list[WithheldNote] = field(default_factory=list)

    @property
    def progress_known(self) -> bool:
        return self.progress.episode is not None or self.progress.chapter is not None

    @property
    def boundary_unlocks(self) -> list[UserProgress]:
        """Distinct progress points the model may ask the user to confirm."""
        seen: list[UserProgress] = []
        for note in self.withheld:
            if note.unlock is not None and note.unlock not in seen:
                seen.append(note.unlock)
        return seen


class Retriever:
    def __init__(self, index: ChromaIndex, k: int = 5, prefilter: bool = True, overfetch: int = 4):
        self.index = index
        self.k = k
        self.prefilter = prefilter
        self.overfetch = overfetch

    @property
    def chapter_to_episode(self):
        return self.index.chapter_to_episode

    def retrieve(self, query: str, progress: UserProgress) -> RetrievalResult:
        result = RetrievalResult(progress=progress)
        ch2ep = self.chapter_to_episode

        where = prefilter_where(progress)
        if where == BLOCK_ALL:
            return result  # D15: no progress -> nothing allowed; the model asks for progress
        candidates = self.index.search(
            query, self.k * self.overfetch, where=where if self.prefilter else None
        )
        result.allowed = [c for c in candidates if is_allowed(c.item.chunk, progress, ch2ep)][: self.k]

        for c in self.index.search(query, self.k):
            if not is_allowed(c.item.chunk, progress, ch2ep):
                result.withheld.append(WithheldNote(boundary_progress(c.item.chunk, progress, ch2ep)))
        return result
