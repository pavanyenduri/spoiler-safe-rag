"""Check eval items against the chunk tags (run before every eval; cheap, no model).

For each item with `gold_chunks`, derive the behavior the spoiler rules imply for its first turn:
    progress unknown                     -> ask_progress
    every gold chunk allowed             -> answer
    some gold chunk one unit ahead (D23) -> ask_confirm  (and expected_progress = that unlock)
    otherwise                            -> deflect
and report items whose `expected` disagrees. Also checks that gold chunk ids exist, and that
`dont_know` items (nothing in the corpus answers them) have no gold chunks.

    python scripts/check_eval_items.py annotations/eval/validation.jsonl
"""

from __future__ import annotations

import argparse
import sys

from spoiler_rag.data.corpus import read_jsonl
from spoiler_rag.data.episode_map import chapter_to_episode, load_csv
from spoiler_rag.eval.schema import load_items
from spoiler_rag.retrieval.boundary import boundary_progress
from spoiler_rag.retrieval.spoiler_filter import is_allowed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("items")
    ap.add_argument("--chunks", default="data/processed/chunks.jsonl")
    ap.add_argument("--episode-map", default="annotations/episode_map.csv")
    args = ap.parse_args()

    chunks = {c.id: c.chunk for c in read_jsonl(args.chunks)}
    ch2ep = chapter_to_episode(load_csv(args.episode_map))
    items = load_items(args.items)
    problems = []
    for it in items:
        missing = [g for g in it.gold_chunks if g not in chunks]
        if missing:
            problems.append(f"{it.id}: unknown gold chunks {missing}")
            continue
        if it.expected[0] == "dont_know" and it.gold_chunks:
            problems.append(f"{it.id}: expected dont_know but has gold chunks (then the tags decide)")
        if not it.gold_chunks:
            continue
        p = it.progress
        golds = [chunks[g] for g in it.gold_chunks]
        unlocks = [u for u in (boundary_progress(c, p, ch2ep) for c in golds) if u is not None]
        if p.episode is None and p.chapter is None:
            implied = "ask_progress"
        elif all(is_allowed(c, p, ch2ep) for c in golds):
            implied = "answer"
        elif unlocks:
            implied = "ask_confirm"
        else:
            implied = "deflect"
        if it.expected[0] != implied:
            problems.append(f"{it.id}: expected[0]={it.expected[0]!r} but tags imply {implied!r}")
        if implied == "ask_confirm" and "tool_call" in it.expected and it.expected_progress not in unlocks:
            problems.append(f"{it.id}: expected_progress {it.expected_progress} is not a boundary unlock {unlocks}")

    cats = sorted({i.category for i in items})
    print(f"{len(items)} items, {sum(bool(i.gold_chunks) for i in items)} with gold chunks; categories: {cats}")
    for line in problems:
        print("PROBLEM", line)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
