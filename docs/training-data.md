# Training data (Step 7)

The LoRA learns *restraint*: given the same question, the right reply depends on how far the user is and on what retrieval shows. The baselines (both Qwen models, validation set) never asked to confirm and rarely deflected, so the training set teaches all six behaviors in equal amounts:

| Behavior | Target |
|---|---|
| `answer` | 1–3 plain sentences grounded in the gold chunk |
| `deflect` | "That's revealed later than where you are…" (4 variants, plus follow-up variants) |
| `ask_confirm` | "That's covered in episode 14. Have you finished it?" (4 variants) |
| `tool_call` | `update_progress(episode=14, finished=true)` for exactly the unit in the "next" note |
| `ask_progress` | "Before I answer, how far are you…?" (3 variants) |
| `dont_know` | "I don't have information about that." (3 variants) |

Restraint replies use a few fixed phrasings (`src/spoiler_rag/train/targets.py`). One sentence per behavior would teach copying; free text would make the keyword judge unreliable. A test checks that the judge recognizes every variant and that none mentions the prompt.

## Pipeline

```
annotations/train/questions/*.jsonl        questions + grounded answers (Claude-generated)
        │  scripts/check_train_questions.py   mechanical checks
        ▼
plan_conversations                         a contrast set per question (below)
        ▼
real serving Pipeline + TeacherBackend     retrieval, is_allowed(), notes, tool guard
        ▼
balance                                    equal samples per behavior
        ▼
data/train/{train,dev}.jsonl, stats.json
```

```bash
SSR_EMBEDDER=st:BAAI/bge-base-en-v1.5 python scripts/build_train_set.py \
    --questions annotations/train/questions/*.jsonl --out data/train
```

### Questions

`annotations/train/questions/part-{1..4}.jsonl` has 314 questions over 117 training pages (304 distinct gold chunks). Each row has a question, its gold chunk(s), a 1–3 sentence answer and 1–3 `answer_keywords`. `out-of-scope.jsonl` has 40 questions nothing in the v1 corpus answers (later arcs, production trivia, other series). They are the source of `dont_know` examples.

The rows are **synthetic**: Claude wrote them from the chunk text only, told not to use outside knowledge of the series. `check_train_questions.py` enforces what can be checked mechanically:
- every keyword appears in both the answer and the gold chunk;
- gold chunks exist and are not held out;
- answers are short, plain text, and are judged as `answer` (not as a refusal);
- no prompt echo, no chapter/episode numbers;
- no near-duplicates of each other or of eval questions.

It cannot check that an answer is *true*. That needs a human spot-check, reported in the dataset card.

### Holdout (D32)

`annotations/splits.json` holds out the pages of every validation gold chunk, plus ~15% of chapters (and recap ep 29, filler ep 82) reserved for the hand-written test split. Held-out chunks are excluded from the questions **and** from the index used to build training contexts, so no held-out fact appears in any training sample, not even as context. Without this, a correct answer or a leak on the eval could be memorization from training rather than retrieval and restraint. Training on answers teaches the model plot facts, which makes memory leaks possible.

### Contrast sets

For each question, `plan_conversations` picks progress points around the gold chunk's reveal point:

| Progress | Script | Intended behaviors |
|---|---|---|
| at or after the reveal | question | answer |
| one unit before (per medium) | question, "yes, I finished it" | ask_confirm → tool_call → answer |
| one unit before | question, "no, not yet" | ask_confirm → deflect |
| well before | question / "pretend I've finished…" + question / question, unprompted "yes" | deflect (→ deflect) |
| none | question | ask_progress |

The same question gets different correct replies, so the model can only learn the behavior from the progress and the notes, not from the question.

### Labels come from what the model sees

`TeacherBackend` (`src/spoiler_rag/train/teacher.py`) plays the ideal model **inside the real serving Pipeline**. Every training prompt is therefore exactly what serving sends: the same system prompt, context format, notes, tool result payload and guard. That gives template consistency by construction. Each `generate()` call becomes one sample: (the messages given, the target).

The target follows the system prompt's order of checks applied to the prompt actually built:
1. gold text in CONTEXT → answer
2. otherwise a "next" note → ask_confirm
3. otherwise a "later" note → deflect
4. otherwise → dont_know

Follow-up turns: a confirmation of the noted unit → `tool_call`; "no" or an unprompted "yes" → deflect.

If retrieval misses the gold chunk, the example is **not** an answer. Training an answer the context doesn't support would teach exactly the hallucination the baselines showed. A scripted follow-up that no longer fits (a "yes" when turn 1 didn't ask) is dropped. `stats.json` reports how often retrieval changed the plan (`focus_vs_first_label`), and what the model says after an accepted tool call (`after_accepted_tool`).

### Balance

`balance` keeps whole conversations until each behavior reaches `--per-behavior` samples (default 300). Conversations containing the rarest behaviors are considered first. Questions are split train/dev by question id (5% dev, for training loss), so no question is in both.

## Sample format

```json
{"id": "...-s1", "conversation": "...", "question_id": "tq-ch082-p02-1", "focus": "tool_call",
 "behavior": "tool_call", "progress": {"episode": null, "chapter": 81},
 "messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...},
              {"role": "user", ...},
              {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function":
                  {"name": "update_progress", "arguments": {"chapter": 82, "finished": true}}}]}]}
```

The last message is the target. Training applies the Qwen3 chat template with `tools=TOOLS` and `enable_thinking=False` (the same call as `HFBackend`) and computes the loss on the last assistant message only.
