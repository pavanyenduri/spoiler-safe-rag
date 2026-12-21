"""Turn collected wiki pages into tagged chunks (Step 3, decision D21).

Tagging rules:
  - Chapter page N, Summary section: one chunk per paragraph (long ones split by sentence),
    `first_chapter = N`. If the paragraph cites episodes via {{Ref|..|ep=..}}, the chunk gets
    `episode_override = max(cited episodes)` (the exact episode, D12; max = conservative when
    a paragraph spans two). Otherwise the episode comes from the map (last episode, D8).
  - Filler episode page N (no numbered chapters), Summary section: `first_chapter = None`,
    `episode_override = N`.
  - Recap episodes (`annotations/recap_episodes.csv`, decision D26) retell earlier canon, so
    they are tagged as canon instead: `first_chapter` = the last chapter adapted by any earlier
    episode, `episode_override = N`. Otherwise D10 would show manga-only readers recaps of
    chapters they haven't read.
  - `annotations/overrides.csv` (chunk_id,episode_override,note) is applied last, e.g. to mark
    a paragraph CUT when the anime never adapted it.

Every chunk keeps its source page as a permanent revision link (CC BY-SA attribution, §7.2).
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

from spoiler_rag.data.wiki_client import WikiPage
from spoiler_rag.data.wikitext import extract_section, ref_episodes, split_paragraphs, to_plain_text
from spoiler_rag.retrieval.spoiler_filter import CUT, Chunk

MIN_WORDS = 12
MAX_WORDS = 250


@dataclass(frozen=True)
class CorpusChunk:
    id: str
    title: str  # e.g. "Chapter 45" or "Episode 29"
    chunk: Chunk

    def to_json(self) -> str:
        c = self.chunk
        return json.dumps({
            "id": self.id,
            "title": self.title,
            "text": c.text,
            "source_page": c.source_page,
            "first_chapter": c.first_chapter,
            "episode_override": c.episode_override,
        }, ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "CorpusChunk":
        d = json.loads(line)
        return cls(d["id"], d["title"], Chunk(
            text=d["text"],
            source_page=d["source_page"],
            first_chapter=d["first_chapter"],
            episode_override=d["episode_override"],
        ))


def _split_long(text: str, max_words: int = MAX_WORDS) -> list[str]:
    if len(text.split()) <= max_words:
        return [text]
    parts, current = [], []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if current and len(" ".join(current + [sentence]).split()) > max_words:
            parts.append(" ".join(current))
            current = []
        current.append(sentence)
    if current:
        parts.append(" ".join(current))
    return parts


def _summary_pieces(page: WikiPage) -> Iterable[tuple[str, list[int]]]:
    """(plain text, cited episodes) for each usable piece of the page's Summary section."""
    section = extract_section(page.wikitext, "Summary")
    if not section:
        return
    for para in split_paragraphs(section):
        eps = ref_episodes(para)  # parse refs before to_plain_text drops the templates
        text = to_plain_text(para)
        for piece in _split_long(text):
            if len(piece.split()) >= MIN_WORDS:
                yield piece, eps


def chunks_from_chapter_page(page: WikiPage, chapter: int) -> list[CorpusChunk]:
    out = []
    for i, (text, eps) in enumerate(_summary_pieces(page)):
        out.append(CorpusChunk(
            id=f"ch{chapter:03d}-p{i:02d}",
            title=page.title,
            chunk=Chunk(text=text, source_page=page.source_page, first_chapter=chapter,
                        episode_override=max(eps) if eps else None),
        ))
    return out


def chunks_from_filler_episode_page(
    page: WikiPage, episode: int, recap_of_chapter: int | None = None
) -> list[CorpusChunk]:
    """Filler chunks; pass `recap_of_chapter` for a recap episode to tag it as canon (D26)."""
    return [
        CorpusChunk(
            id=f"ep{episode:03d}-p{i:02d}",
            title=page.title,
            chunk=Chunk(text=text, source_page=page.source_page, first_chapter=recap_of_chapter,
                        episode_override=episode),
        )
        for i, (text, _) in enumerate(_summary_pieces(page))
    ]


def load_recap_episodes(path: str | Path) -> set[int]:
    path = Path(path)
    if not path.exists():
        return set()
    with path.open(newline="") as f:
        return {int(rec["episode"]) for rec in csv.DictReader(f)}


def load_overrides(path: str | Path) -> dict[str, int | str]:
    """chunk_id -> int episode or "CUT". Missing file = no overrides."""
    path = Path(path)
    if not path.exists():
        return {}
    out: dict[str, int | str] = {}
    with path.open(newline="") as f:
        for rec in csv.DictReader(f):
            value = rec["episode_override"].strip()
            out[rec["chunk_id"].strip()] = CUT if value.upper() == CUT else int(value)
    return out


def apply_overrides(chunks: list[CorpusChunk], overrides: dict[str, int | str]) -> list[CorpusChunk]:
    unknown = set(overrides) - {c.id for c in chunks}
    if unknown:
        raise ValueError(f"overrides reference unknown chunk ids: {sorted(unknown)}")
    return [
        replace(c, chunk=replace(c.chunk, episode_override=overrides[c.id])) if c.id in overrides else c
        for c in chunks
    ]


def write_jsonl(chunks: list[CorpusChunk], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(c.to_json() + "\n" for c in chunks))


def read_jsonl(path: str | Path) -> list[CorpusChunk]:
    return [CorpusChunk.from_json(line) for line in Path(path).read_text().splitlines() if line.strip()]
