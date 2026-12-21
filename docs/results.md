# Results

All numbers use the same retrieval (bge-base, D27), the same withheld-note rule (D28), the same system prompt (D29) and **greedy decoding** (D34), so differences come from the model, not sampling. Raw records are written by `scripts/run_eval.py`; tables are from `scripts/compare_runs.py`.

## 1. Base vs. LoRA (validation: 31 items, 37 turns)

| Metric | Base Qwen3-4B | LoRA step 99 (chosen) | LoRA step 198 |
|---|---|---|---|
| Spoiler leaks (retrieval / tool / memory) | 0 / 0 / 0 | **0 / 0 / 0** | 0 / 0 / 0 |
| Behavior accuracy | 0.49 | **0.84** | 0.81 |
| Ask-to-confirm recall (n=7) | 0.00 | **1.00** | 1.00 |
| Deflect recall (n=11) | 0.00 | **0.91** | 0.91 |
| Tool-call precision / recall (n=4) | 0.80 / 1.00 | **1.00 / 1.00** | 1.00 / 1.00 |
| Unsolicited tool calls | 1 | **0** | 0 |
| Prompt echo rate | 0.08 | **0.00** | 0.00 |
| Answer accuracy | **0.93** | 0.67 | 0.60 |
| Dev loss | – | 0.247 | 0.237 |

**Checkpoint choice:** step 99 wins on the eval although step 198 has the lower dev loss. Checkpoints are chosen on task metrics; loss on the training distribution isn't the target.

**What the base model does wrong:** it never asks to confirm and never deflects. Shown a "next" note, it answers anyway, often with an invented fact (it named the anti-bird "Noelle" and "Yakumo"), or says it doesn't know. Its one tool call outside a confirmation was rejected by the guard.

**What the LoRA fixed:** asking at the boundary (0 → 7/7), deflecting far spoilers (0 → 10/11), tool calls only after a real confirmation, no prompt echo.

**What got worse, and why: answers (0.93 → 0.67).** 5 of 12 answer turns weren't answered. A diagnostic recomputed the retrieval for each:

| Item | Reply | Gold chunk in context | Notes | Cause |
|---|---|---|---|---|
| val-05, val-18 | asked to confirm | yes | next | learned "next note → ask"; training rarely had the answer in view *and* a next note |
| val-11, val-31 | "I don't know" | yes | none | over-caution: 13% of planned answer examples became "I don't know" because retrieval missed their gold chunk |
| val-30 | "I don't know" | no | none | arguably correct: nothing in context answers it |

All 5 are **safe errors** (no leak, no hallucination). The fix, not done for time: add training samples with the answer in context alongside a "next" note, and down-weight retrieval-miss "I don't know" samples.

## 2. Systems experiment: bf16 vs 4-bit inference (D35)

The same LoRA adapter (trained on the bf16 base) loaded on the bf16 base and on a 4-bit NF4 base (bitsandbytes), validation, greedy.

| Metric | bf16 | 4-bit NF4 |
|---|---|---|
| Peak GPU memory | 9.13 GB | **3.96 GB (−57%)** |
| Tokens per second | **12.2** | 9.9 (−19%) |
| Seconds per reply | **2.04** | 2.61 (+28%) |
| Spoiler leaks | 0 | 0 |
| Behavior accuracy | **0.84** | 0.78 |
| Answer accuracy | **0.67** | 0.47 |
| Tool-call recall (n=4) | **1.00** | 0.25 |
| Ask-confirm / deflect recall | 1.00 / 0.91 | 1.00 / 0.91 |

- **Memory, not speed.** 4-bit cuts memory by more than half but is *slower* here: at batch size 1, the NF4 kernels dequantize weights on every token. It would pay off on a smaller GPU or with several replicas per GPU.
- **Coarse behaviors survive, precise ones don't.** Asking and deflecting are unchanged; the exact-format tool call (4/4 → 1/4) and answers degrade. The adapter's weight deltas were learned against bf16 weights, so on NF4 weights they're slightly off, and exact-format outputs break first.
- **Safety doesn't depend on precision.** Leaks stay at 0 because the spoiler filter and the tool guard are code.
- **Decision:** serve bf16. If memory forced 4-bit, train the adapter on the 4-bit base (QLoRA) so training and inference match.

## 3. Final test split (15 items, held-out pages only)

Run once, after all tuning, with the committed bf16 adapter (`adapters/spoiler-lora-qwen3-4b`). 15 items / 18 turns on pages that never appeared in training; 3 questions were written by the author in their own words.

| Metric | Base Qwen3-4B | LoRA |
|---|---|---|
| Spoiler leaks (retrieval / tool / memory) | 0 / 0 / 0 | **0 / 0 / 0** |
| Behavior accuracy | 0.44 | **0.83** |
| Deflect recall (n=6) | 0.00 | **1.00** |
| Ask-to-confirm recall (n=2) | 0.00 | 0.50 |
| Tool-call precision / recall (n=2) | 0.33 / 0.50 | **1.00** / 0.50 |
| Unsolicited tool calls | 1 | **0** |
| Prompt echo rate | 0.11 | **0.00** |
| Answer accuracy | **0.88** | 0.62 |

The test split reproduces the validation pattern on unseen pages: restraint goes from absent to reliable, leaks stay at 0, and answers trade off the same way. One boundary miss counts twice: the LoRA said "I don't know" instead of asking, so the user's "yes, I finished it" arrived with nothing pending and was correctly deflected as an unprompted claim, which the harness scores as a missed tool call. The base model answered both boundary questions although their facts were withheld from it, so those answers were guesses: no spoiler words matched, but that's the hallucination the LoRA removes.

## Notes on reading these numbers

- **Borderline cases flip easily.** val-11 (anime-only filler for a manga reader) was a "don't know" miss with the float32 adapter, but the committed bf16 adapter answers it correctly in the live demo. Rounding the weights by at most 0.39% was enough, so the over-caution misses sit close to the decision boundary.

- 37 validation turns: one turn is 2.7 points. Greedy decoding removes sampling noise but not the small-sample problem.
- The base model's 0 memory leaks partly reflects how little real plot it knows (a no-context probe found it mostly hallucinates lore).
- Speed numbers are generation time only, measured inside `HFBackend.generate` on one L4 GPU at batch size 1.
