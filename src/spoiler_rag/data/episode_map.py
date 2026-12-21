"""Episode map: which manga chapters each anime episode adapts.

Source: the `chapter=` field of each episode page's infobox on the wiki (decision D24).
The committed artifact is `annotations/episode_map.csv`:

    episode,chapters,other_sources,is_filler
    24,28;29;32,,false
    29,,,true
    55,,Stubborn Bull Book,true

`chapters` is a `;`-separated list, because real episodes adapt non-contiguous chapters
(ep 24 adapts 28, 29 and 32) and some chapters out of order (ep 89 adapts 138-139 and
ep 91 adapts 136-138). `other_sources` holds non-chapter sources such as extra chapters
or light novels. An episode with no numbered chapters is treated as filler (D21).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from spoiler_rag.retrieval.spoiler_filter import ChapterToEpisode

_LINK_TARGET = re.compile(r"\[\[([^\[\]|]+)(?:\|[^\[\]]*)?\]\]")
_CHAPTER_TITLE = re.compile(r"^Chapter (\d+)$")


@dataclass(frozen=True)
class EpisodeRow:
    episode: int
    chapters: tuple[int, ...]
    other_sources: tuple[str, ...] = ()

    @property
    def is_filler(self) -> bool:
        """No numbered manga chapter: anime-original (or adapted from a non-manga source)."""
        return not self.chapters


def parse_chapter_field(value: str | None) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Parse an infobox value like '[[Chapter 1]]<br />[[Extra Chapter 4]]'."""
    if not value or value.startswith("|"):  # blank field
        return (), ()
    chapters, others = [], []
    for target in _LINK_TARGET.findall(value):
        target = target.strip()
        m = _CHAPTER_TITLE.match(target)
        if m:
            chapters.append(int(m.group(1)))
        else:
            others.append(target)
    return tuple(sorted(set(chapters))), tuple(others)


def chapter_to_episode(rows: list[EpisodeRow]) -> ChapterToEpisode:
    """Each chapter -> the LAST episode that adapts it (D8: conservative, over-blocks)."""
    mapping: ChapterToEpisode = {}
    for row in rows:
        for ch in row.chapters:
            mapping[ch] = max(mapping.get(ch, row.episode), row.episode)
    return mapping


def last_chapter_before(rows: list[EpisodeRow], episode: int) -> int | None:
    """Highest chapter adapted by any episode before `episode` (what a recap can cover)."""
    chapters = [ch for row in rows if row.episode < episode for ch in row.chapters]
    return max(chapters) if chapters else None


def filler_episodes(rows: list[EpisodeRow]) -> set[int]:
    return {row.episode for row in rows if row.is_filler}


def write_csv(rows: list[EpisodeRow], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "chapters", "other_sources", "is_filler"])
        for row in sorted(rows, key=lambda r: r.episode):
            w.writerow([
                row.episode,
                ";".join(str(c) for c in row.chapters),
                ";".join(row.other_sources),
                str(row.is_filler).lower(),
            ])


def load_csv(path: str | Path) -> list[EpisodeRow]:
    rows = []
    with Path(path).open(newline="") as f:
        for rec in csv.DictReader(f):
            chapters = tuple(int(c) for c in rec["chapters"].split(";") if c.strip())
            others = tuple(s for s in rec["other_sources"].split(";") if s.strip())
            row = EpisodeRow(int(rec["episode"]), chapters, others)
            if rec["is_filler"].strip().lower() != str(row.is_filler).lower():
                raise ValueError(f"episode {row.episode}: is_filler column disagrees with chapters")
            rows.append(row)
    episodes = [r.episode for r in rows]
    if len(episodes) != len(set(episodes)):
        raise ValueError("duplicate episode rows in episode map")
    return rows
