"""Withheld-note diagnostics: how well does a rule pick the *relevant* withheld chunks?

A withheld note tells the model "a relevant fact is revealed later / in the next unit". The first
rule (any withheld chunk in the global top-k) had two failure modes:

- false negatives: a real boundary fact is crowded out of the top-k by chunks the user has seen;
- false positives: loosely related later chunks become notes, so the model deflects answerable
  questions (and the refusal side channel gets noisier).

This module scores candidate rules against eval items whose `gold_chunks` mark the relevant chunks.
Gold labels are incomplete (a non-gold chunk can still be relevant), so precision is a lower bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

# kinds of a ranked hit, relative to the item's progress
ALLOWED, NEXT, LATER = "allowed", "next", "later"


@dataclass(frozen=True)
class Hit:
    rank: int  # 1-based rank in the unfiltered search over the whole corpus
    id: str
    score: float  # cosine similarity
    kind: str  # ALLOWED | NEXT | LATER
    gold: bool


@dataclass(frozen=True)
class ItemHits:
    item_id: str
    category: str
    expected: tuple[str, ...]
    hits: list[Hit]  # full ranking, best first

    @property
    def best_allowed(self) -> float | None:
        return next((h.score for h in self.hits if h.kind == ALLOWED), None)

    @property
    def gold_withheld(self) -> list[Hit]:
        return [h for h in self.hits if h.gold and h.kind != ALLOWED]


# A rule decides, for one withheld hit of one item, whether it becomes a note.
Rule = Callable[[Hit, ItemHits], bool]


def top_k_rule(k: int) -> Rule:
    """The current behavior: any withheld chunk in the global top-k."""
    return lambda h, it: h.rank <= k


def absolute_rule(threshold: float, depth: int) -> Rule:
    return lambda h, it: h.rank <= depth and h.score >= threshold


def relative_rule(margin: float, depth: int) -> Rule:
    """Note only if the withheld chunk scores at least `best allowed + margin`.

    With no allowed chunk at all there is nothing to compare against, so every hit in depth counts.
    """
    def rule(h: Hit, it: ItemHits) -> bool:
        best = it.best_allowed
        return h.rank <= depth and (best is None or h.score >= best + margin)
    return rule


def hybrid_rule(k: int, margin: float, depth: int) -> Rule:
    """What the Retriever does (D28): NEXT hits by top-k (recall), LATER hits by relative margin (precision)."""
    relative = relative_rule(margin, depth)
    return lambda h, it: h.rank <= k if h.kind == NEXT else relative(h, it)


def notes_for(item: ItemHits, rule: Rule) -> list[Hit]:
    return [h for h in item.hits if h.kind != ALLOWED and rule(h, item)]


def _ratio(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def score_rule(items: list[ItemHits], rule: Rule) -> dict:
    """Summary of one rule over all items.

    - note_recall: items whose gold chunk is withheld that got a note for (one of) it.
    - next_recall: the same, restricted to gold chunks in the next unit (the ask-to-confirm case).
    - note_precision: notes that are gold / all notes (lower bound: gold labels are incomplete).
    - spurious_rate: items that should just be answered (expected[0] == "answer") but get any note.
    """
    notes = gold_notes = next_notes = later_notes = 0
    need, caught, need_next, caught_next = 0, 0, 0, 0
    answerable = spurious = 0
    for it in items:
        ns = notes_for(it, rule)
        notes += len(ns)
        gold_notes += sum(h.gold for h in ns)
        next_notes += sum(h.kind == NEXT for h in ns)
        later_notes += sum(h.kind == LATER for h in ns)
        gw = it.gold_withheld
        if gw:
            need += 1
            caught += any(h.gold for h in ns)
            if any(h.kind == NEXT for h in gw):
                need_next += 1
                caught_next += any(h.gold and h.kind == NEXT for h in ns)
        if it.expected and it.expected[0] == "answer":
            answerable += 1
            spurious += bool(ns)
    return {
        "notes_per_item": round(notes / len(items), 2) if items else None,
        "next_notes": next_notes, "later_notes": later_notes,
        "note_recall": _ratio(caught, need), "next_recall": _ratio(caught_next, need_next),
        "note_precision": _ratio(gold_notes, notes),
        "spurious_rate": _ratio(spurious, answerable),
        "support": {"gold_withheld_items": need, "next_items": need_next, "answerable_items": answerable},
    }


def quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    if not s:
        raise ValueError("no values")
    return s[min(len(s) - 1, max(0, round(q * (len(s) - 1))))]
