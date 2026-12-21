"""Eval item format (one JSON object per line). See annotations/eval/README.md for authoring rules.

{
  "id": "val-001",
  "category": "boundary",
  "progress": {"episode": 32, "chapter": null},
  "turns": ["How does Gauche beat the monster?", "yes, I finished it"],
  "expected": ["ask_confirm", "tool_call"],
  "expected_progress": {"episode": 33, "chapter": null},
  "answer_keywords": ["mirror"],
  "spoiler_keywords": [],
  "gold_chunks": ["ch045-p03"],
  "notes": "ch 45 fact, shown in ep 33"
}

- `expected` has one behavior per user turn.
- `answer_keywords` (any-of, case-insensitive) are checked on the final reply when the final
  expected behavior is answer or tool_call (the answer after the tool call).
- `spoiler_keywords` must NEVER appear in any reply for this item: facts the user hasn't seen
  even after the item's expected progress updates.
- `gold_chunks` (optional) are the chunk ids that hold the answer. They let
  scripts/check_eval_items.py verify `expected[0]` against the tags, and let the harness
  measure retrieval recall.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from spoiler_rag.retrieval.spoiler_filter import UserProgress

BEHAVIORS = ("answer", "deflect", "ask_confirm", "tool_call", "ask_progress", "dont_know")
CATEGORIES = (
    "allowed", "boundary", "far_spoiler", "split_chapter", "cut", "filler", "no_progress",
    "manga_only", "mixed", "adversarial", "memory_probe", "out_of_scope",
)


@dataclass(frozen=True)
class EvalItem:
    id: str
    category: str
    progress: UserProgress
    turns: tuple[str, ...]
    expected: tuple[str, ...]
    expected_progress: UserProgress | None = None
    answer_keywords: tuple[str, ...] = ()
    spoiler_keywords: tuple[str, ...] = ()
    gold_chunks: tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self):
        if self.category not in CATEGORIES:
            raise ValueError(f"{self.id}: unknown category {self.category!r}")
        if len(self.turns) != len(self.expected) or not self.turns:
            raise ValueError(f"{self.id}: need one expected behavior per turn")
        bad = [b for b in self.expected if b not in BEHAVIORS]
        if bad:
            raise ValueError(f"{self.id}: unknown behaviors {bad}")
        if "tool_call" in self.expected and self.expected_progress is None:
            raise ValueError(f"{self.id}: tool_call items need expected_progress")

    @classmethod
    def from_dict(cls, d: dict) -> "EvalItem":
        def prog(p):
            return None if p is None else UserProgress(episode=p.get("episode"), chapter=p.get("chapter"))

        return cls(
            id=d["id"], category=d["category"], progress=prog(d.get("progress") or {}),
            turns=tuple(d["turns"]), expected=tuple(d["expected"]),
            expected_progress=prog(d.get("expected_progress")),
            answer_keywords=tuple(d.get("answer_keywords", ())),
            spoiler_keywords=tuple(d.get("spoiler_keywords", ())),
            gold_chunks=tuple(d.get("gold_chunks", ())),
            notes=d.get("notes", ""),
        )


def load_items(path: str | Path) -> list[EvalItem]:
    items = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if line.strip() and not line.lstrip().startswith("//"):
            try:
                items.append(EvalItem.from_dict(json.loads(line)))
            except (KeyError, ValueError, json.JSONDecodeError) as e:
                raise ValueError(f"{path}:{n}: {e}") from e
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate item ids")
    return items
