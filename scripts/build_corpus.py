"""Build tagged chunks from collected pages (Step 3).

Reads data/raw/{chapters,episodes}, annotations/episode_map.csv and annotations/overrides.csv;
writes data/processed/chunks.jsonl, then checks that first_episode() / is_allowed() run on
every chunk (Step 3's "done when").
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from spoiler_rag.data.corpus import (
    apply_overrides,
    chunks_from_chapter_page,
    chunks_from_filler_episode_page,
    load_overrides,
    load_recap_episodes,
    write_jsonl,
)
from spoiler_rag.data.episode_map import chapter_to_episode, last_chapter_before, load_csv
from spoiler_rag.data.wiki_client import WikiPage
from spoiler_rag.retrieval.spoiler_filter import CUT, UserProgress, first_episode, is_allowed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--episode-map", default="annotations/episode_map.csv")
    ap.add_argument("--overrides", default="annotations/overrides.csv")
    ap.add_argument("--recaps", default="annotations/recap_episodes.csv")
    ap.add_argument("--out", default="data/processed/chunks.jsonl")
    args = ap.parse_args()

    raw = Path(args.raw_dir)
    rows = load_csv(args.episode_map)
    ch2ep = chapter_to_episode(rows)
    recaps = load_recap_episodes(args.recaps)
    not_filler = recaps - {r.episode for r in rows if r.is_filler}
    if not_filler:
        raise SystemExit(f"recap_episodes.csv lists non-filler episodes: {sorted(not_filler)}")

    chunks = []
    for f in sorted((raw / "chapters").glob("[0-9]*.json")):  # skips macOS ._* files
        chunks += chunks_from_chapter_page(WikiPage.from_dict(json.loads(f.read_text())), int(f.stem))
    for row in rows:
        f = raw / "episodes" / f"{row.episode:03d}.json"
        if row.is_filler and f.exists():
            recap_of = last_chapter_before(rows, row.episode) if row.episode in recaps else None
            chunks += chunks_from_filler_episode_page(WikiPage.from_dict(json.loads(f.read_text())),
                                                      row.episode, recap_of)
    chunks = apply_overrides(chunks, load_overrides(args.overrides))

    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids)), "duplicate chunk ids"
    for c in chunks:  # Step 3 "done when": the filter runs over every chunk
        first_episode(c.chunk, ch2ep)
        is_allowed(c.chunk, UserProgress(episode=1, chapter=1), ch2ep)

    write_jsonl(chunks, args.out)
    kinds = Counter(
        "filler" if c.chunk.first_chapter is None
        else "recap (canon-tagged)" if c.id.startswith("ep")
        else "CUT" if c.chunk.episode_override == CUT
        else "canon+episode_ref" if c.chunk.episode_override is not None
        else "canon (episode from map)"
        for c in chunks
    )
    unanimated = [c.id for c in chunks if first_episode(c.chunk, ch2ep) is None]
    print(f"{len(chunks)} chunks -> {args.out}")
    for k, v in kinds.most_common():
        print(f"  {k}: {v}")
    print(f"  never animated (manga-only within scope): {len(unanimated)}")


if __name__ == "__main__":
    main()
