"""Check training questions mechanically (Step 7). Run after every edit; exit code 1 on problems.

    python scripts/check_train_questions.py annotations/train/questions/*.jsonl

Checks: format, gold chunks exist and are not held out (annotations/splits.json), answer is short
plain text whose keywords appear in the gold chunk, answer doesn't look like a restraint reply or
prompt echo, no chapter/episode numbers, no near-duplicates of eval questions or of each other.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from spoiler_rag.data.corpus import read_jsonl
from spoiler_rag.eval.schema import load_items
from spoiler_rag.train.questions import load_questions, validate
from spoiler_rag.train.splits import Holdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--chunks", default="data/processed/chunks.jsonl")
    ap.add_argument("--splits", default="annotations/splits.json")
    ap.add_argument("--eval", nargs="*", default=["annotations/eval/validation.jsonl", "annotations/eval/test.jsonl"])
    args = ap.parse_args()

    chunk_text = {c.id: c.chunk.text for c in read_jsonl(args.chunks)}
    eval_qs = [t for f in args.eval if Path(f).exists() for it in load_items(f) for t in it.turns]
    questions = load_questions(args.files)
    problems = validate(questions, chunk_text, Holdout.load(args.splits), eval_qs)
    pages = Counter(g.split("-")[0] for q in questions for g in q.gold_chunks[:1])
    print(f"{len(questions)} questions ({sum(q.out_of_scope for q in questions)} out of scope), "
          f"{len(pages)} pages, {len({g for q in questions for g in q.gold_chunks})} distinct gold chunks")
    for p in problems:
        print("PROBLEM", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
