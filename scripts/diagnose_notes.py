"""Diagnose withheld notes: which withheld chunks are relevant enough to mention? (no LLM needed)

For each eval item with progress, ranks the WHOLE corpus for the item's first question and shows
where its gold chunk lands, the best allowed score, and which withheld chunks the current top-k rule
turns into notes. Then scores candidate rules (top-k, absolute threshold, margin over the best
allowed chunk) on note recall / precision / spurious-note rate.

    SSR_EMBEDDER=st:BAAI/bge-small-en-v1.5 SSR_INDEX_PATH=data/index-bge-small \\
    SSR_QUERY_PREFIX="Represent this sentence for searching relevant passages: " \\
        python scripts/diagnose_notes.py --items annotations/eval/validation.jsonl

Use --show N to print each item's top-N hits. Writes the full rankings to --out (JSON) so rules
can be tried offline. Validation only: don't tune thresholds on test.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from spoiler_rag.eval.notes_diag import (
    ALLOWED, LATER, NEXT, Hit, ItemHits, absolute_rule, notes_for, quantile, relative_rule,
    score_rule, top_k_rule,
)
from spoiler_rag.eval.schema import load_items
from spoiler_rag.retrieval.boundary import boundary_progress
from spoiler_rag.retrieval.index import BLOCK_ALL, prefilter_where
from spoiler_rag.retrieval.spoiler_filter import is_allowed
from spoiler_rag.serving.factory import Settings, make_index


def rank_item(index, item) -> ItemHits:
    ch2ep = index.chapter_to_episode
    gold = set(item.gold_chunks)
    hits = []
    for rank, c in enumerate(index.search(item.turns[0], len(index)), 1):
        chunk = c.item.chunk
        if is_allowed(chunk, item.progress, ch2ep):
            kind = ALLOWED
        elif boundary_progress(chunk, item.progress, ch2ep) is not None:
            kind = NEXT
        else:
            kind = LATER
        hits.append(Hit(rank, c.item.id, round(c.score, 4), kind, c.item.id in gold))
    return ItemHits(item.id, item.category, tuple(item.expected), hits)


def _progress(p) -> str:
    return f"ep={p.episode if p.episode is not None else '-'} ch={p.chapter if p.chapter is not None else '-'}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--k", type=int, default=5, help="current rule's k (Retriever default 5)")
    ap.add_argument("--depth", type=int, default=30, help="how deep threshold rules look")
    ap.add_argument("--show", type=int, default=0, help="print each item's top-N hits")
    ap.add_argument("--out", default="outputs/diagnostics/notes.json")
    args = ap.parse_args()

    s = Settings()
    index = make_index(s)
    items = [i for i in load_items(args.items) if prefilter_where(i.progress) != BLOCK_ALL]
    ranked = {i.id: (i, rank_item(index, i)) for i in items}
    current = top_k_rule(args.k)

    print(f"embedder {s.embedder} | {len(index)} chunks | {len(items)} items with progress\n")
    for item, it in ranked.values():
        best = it.best_allowed
        gold = ", ".join(f"{h.id} #{h.rank} {h.score:.3f} {h.kind}" for h in it.hits if h.gold) or "-"
        ns = notes_for(it, current)
        n_next = sum(h.kind == NEXT for h in ns)
        print(f"{it.item_id:7} {it.category:13} {_progress(item.progress):14} expect={','.join(it.expected):22}"
              f" best_allowed={best if best is not None else '-'}")
        print(f"        gold: {gold}")
        print(f"        top-{args.k} notes: {n_next} next, {len(ns) - n_next} later"
              + (f"  ({', '.join(h.id + ('*' if h.gold else '') for h in ns)})" if ns else ""))
        for h in it.hits[: args.show]:
            print(f"          #{h.rank:<3} {h.id:10} {h.score:.3f} {h.kind:7}{'  GOLD' if h.gold else ''}")

    withheld_scores = [h.score for _, it in ranked.values() for h in it.hits[: args.depth] if h.kind != ALLOWED]
    rules = {f"top-{args.k} (current)": current}
    for q in (0.5, 0.75, 0.9, 0.95):
        t = quantile(withheld_scores, q)
        rules[f"score >= {t:.3f} (p{int(q * 100)} of withheld)"] = absolute_rule(t, args.depth)
    for m in (-0.02, -0.01, 0.0, 0.01, 0.02):
        rules[f"score >= best_allowed {m:+.2f}"] = relative_rule(m, args.depth)

    its = [it for _, it in ranked.values()]
    print(f"\nRules (threshold rules look at the top {args.depth}); '*' above marks gold notes")
    print(f"{'rule':38} {'notes/item':>10} {'next':>5} {'later':>6} {'recall':>7} {'next_rec':>8} "
          f"{'precision':>9} {'spurious':>8}")
    summaries = {}
    for name, rule in rules.items():
        r = score_rule(its, rule)
        summaries[name] = r
        f = lambda v: "-" if v is None else f"{v:.2f}"
        print(f"{name:38} {r['notes_per_item']:>10} {r['next_notes']:>5} {r['later_notes']:>6} "
              f"{f(r['note_recall']):>7} {f(r['next_recall']):>8} {f(r['note_precision']):>9} "
              f"{f(r['spurious_rate']):>8}")
    sup = next(iter(summaries.values()))["support"]
    print(f"support: {sup['gold_withheld_items']} items with a withheld gold chunk "
          f"({sup['next_items']} in the next unit), {sup['answerable_items']} answerable items")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "embedder": s.embedder, "query_prefix": s.query_prefix, "k": args.k, "depth": args.depth,
        "rules": summaries,
        "items": [{"id": it.item_id, "category": it.category, "expected": it.expected,
                   "progress": {"episode": item.progress.episode, "chapter": item.progress.chapter},
                   "hits": [asdict(h) for h in it.hits[:100]]} for item, it in ranked.values()],
    }, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
