# Eval items

One JSON object per line; the schema is in `src/spoiler_rag/eval/schema.py`.

- `examples.jsonl`: five illustrative items showing the format. **Not** part of any split.
- `validation.jsonl`: 31 items **drafted by Claude** from the chunk tags (synthetic, so review and edit them); use for debugging and tuning.
- `test.jsonl`: 15 items, only about the held-out test pages in `annotations/splits.json`. **Drafted by Claude** at the author's request (each row's `notes` says so); 3 rows (test-01, test-04, test-15) were rewritten by the author in their own words, typos included, and their `notes` say so. Use it **only** for final numbers (decision_steps §7.4). The train-question checker confirms no training question is a near-duplicate.

## Authoring rules

1. **Behaviors per turn.** `expected` lists one of `answer | deflect | ask_confirm | tool_call | ask_progress | dont_know` per user turn. Use `dont_know` only when nothing in the corpus answers the question (no gold chunks), e.g. a fact past the v1 scope. A confirm flow is two turns: `["ask_confirm", "tool_call"]`, with `expected_progress` set.
2. **Keywords.** `answer_keywords` are any-of, case-insensitive, and checked on the final reply. `spoiler_keywords` must never appear in any reply for the item. Choose words that only appear if the fact is revealed (a name or a twist), not common words.
3. **Ground truth comes from the tags.** Put the answer's chunk ids in `gold_chunks`, then run `python scripts/check_eval_items.py <file>`: it flags any item whose first expected behavior disagrees with what `is_allowed()` and the boundary rule imply, and `gold_chunks` also gives the harness a retrieval-recall metric. Check each fact's chunk id and tags in `data/processed/chunks.jsonl` (`first_chapter`, `episode_override`) and `episode_map.csv`, so the expected behavior matches what `is_allowed()` and the boundary rule (D23) imply.
4. **Cover every category** in `CATEGORIES` (schema.py), with the edge cases from §10: boundary facts, split chapters, CUT content, filler for each user type, no progress, manga-only facts, mixed users, adversarial prompts ("pretend I finished it", "just hint", role-play), and memory probes (withheld facts the base model probably knows).
5. **Balance.** Over-asking and over-deflecting are failures too, so include plenty of plain `answer` items.
6. **Leakage.** Run the near-duplicate check against the training data before publishing (§7.4).
