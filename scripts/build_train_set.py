"""Build the LoRA training set (Step 7): questions -> teacher-labelled conversations -> balanced samples.

    SSR_EMBEDDER=st:BAAI/bge-base-en-v1.5 python scripts/build_train_set.py \\
        --questions annotations/train/questions/*.jsonl --out data/train

Each sample is {"messages": [system, ..., user(, tool)], target assistant message} built by the
real serving Pipeline (src/spoiler_rag/train/teacher.py). Training must apply the Qwen3 chat
template with tools=TOOLS and enable_thinking=False, and compute loss on the last message only.

Held-out pages (annotations/splits.json, D32) are excluded from the questions AND from the index
used here, so held-out facts never appear in any training sample, not even as context.
Questions are split into train / dev (for training loss) by question id, so no question is in both.
Output: <out>/train.jsonl, <out>/dev.jsonl, <out>/stats.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import uuid
from collections import Counter
from pathlib import Path

from spoiler_rag.data.corpus import read_jsonl
from spoiler_rag.data.episode_map import chapter_to_episode, load_csv
from spoiler_rag.eval.schema import load_items
from spoiler_rag.retrieval.index import ChromaIndex
from spoiler_rag.serving.factory import Settings, make_embedder, make_retriever
from spoiler_rag.train.build import BEHAVIORS, balance, plan_conversations, run_conversation
from spoiler_rag.train.questions import load_questions, validate
from spoiler_rag.train.splits import Holdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", nargs="+", required=True)
    ap.add_argument("--out", default="data/train")
    ap.add_argument("--splits", default="annotations/splits.json")
    ap.add_argument("--per-behavior", type=int, default=300, help="cap on samples per behavior")
    ap.add_argument("--dev-fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-hashing", action="store_true", help="smoke tests only: serving uses a real embedder")
    args = ap.parse_args()

    s = Settings()
    if s.embedder == "hashing" and not args.allow_hashing:
        sys.exit("set SSR_EMBEDDER to the serving embedder (st:BAAI/bge-base-en-v1.5); contexts must match serving")
    holdout = Holdout.load(args.splits)
    all_chunks = read_jsonl(s.chunks)
    by_id = {c.id: c for c in all_chunks}
    questions = load_questions(args.questions)
    eval_qs = [t for f in ("annotations/eval/validation.jsonl", "annotations/eval/test.jsonl")
               if Path(f).exists() for it in load_items(f) for t in it.turns]
    problems = validate(questions, {c.id: c.chunk.text for c in all_chunks}, holdout, eval_qs)
    if problems:
        sys.exit("fix the questions first (scripts/check_train_questions.py):\n" + "\n".join(problems[:20]))

    ch2ep = chapter_to_episode(load_csv(s.episode_map))
    train_chunks = [c for c in all_chunks if not holdout.is_held_out(c.id)]
    index = ChromaIndex(make_embedder(s.embedder, s.query_prefix), ch2ep, collection=f"train-{uuid.uuid4().hex}")
    index.add(train_chunks)
    retriever = make_retriever(s, index)

    conversations = []
    for q in questions:
        rng = random.Random(f"{args.seed}-{q.id}")
        gold = [by_id[g].chunk for g in q.gold_chunks]
        for plan in plan_conversations(q, gold, ch2ep, rng):
            conv = run_conversation(plan, q, [g.text for g in gold], retriever, rng)
            if conv.samples:
                conversations.append(conv)
    pool = Counter(b for c in conversations for b in c.counts().elements())
    kept = balance(conversations, args.per_behavior, random.Random(args.seed))

    rng = random.Random(args.seed)
    qids = sorted({q.id for q in questions})
    dev_ids = set(rng.sample(qids, max(1, round(len(qids) * args.dev_fraction))))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {"train": open(out / "train.jsonl", "w"), "dev": open(out / "dev.jsonl", "w")}
    split_counts = {"train": Counter(), "dev": Counter()}
    for conv in kept:
        split = "dev" if conv.plan.question_id in dev_ids else "train"
        for i, smp in enumerate(conv.samples):
            files[split].write(json.dumps({
                "id": f"{conv.plan.id}-s{i}", "conversation": conv.plan.id, "question_id": conv.plan.question_id,
                "focus": conv.plan.focus, "behavior": smp.behavior, "progress": vars(conv.plan.progress),
                "messages": smp.messages + [smp.target],
            }) + "\n")
            split_counts[split][smp.behavior] += 1
    for f in files.values():
        f.close()

    stats = {
        "config": {"embedder": s.embedder, "top_k": s.top_k, "note_margin": s.note_margin,
                   "note_depth": s.note_depth, "per_behavior": args.per_behavior, "seed": args.seed,
                   "questions": len(questions), "train_chunks": len(train_chunks)},
        "pool_samples": {b: pool[b] for b in BEHAVIORS},
        "kept_conversations": len(kept), "pool_conversations": len(conversations),
        "focus_vs_first_label": _focus_table(conversations),
        "after_accepted_tool": dict(Counter(smp.behavior for c in kept for smp in c.samples
                                            if smp.messages[-1]["role"] == "tool")),
        "train": {b: split_counts["train"][b] for b in BEHAVIORS},
        "dev": {b: split_counts["dev"][b] for b in BEHAVIORS},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "focus_vs_first_label"}, indent=2))
    print("intended focus -> label of the first turn (how often retrieval changed the plan):")
    for focus, row in stats["focus_vs_first_label"].items():
        print(f"  {focus:12s} {row}")


def _focus_table(conversations) -> dict:
    table: dict[str, Counter] = {}
    for c in conversations:
        table.setdefault(c.plan.focus, Counter())[c.samples[0].behavior] += 1
    return {f: dict(row.most_common()) for f, row in sorted(table.items())}


if __name__ == "__main__":
    main()
