# Action plan

A spoiler-safe lore assistant for *Black Clover*: it answers using only what the user has already seen, by anime episode, manga chapter, or both. Code decides which facts the model may see; a LoRA fine-tune teaches the model how to respond.

> Unofficial fan project. Not affiliated with or endorsed by the series' creators, publishers or studios.

## Key decisions

| Area | Chosen (over) | Why |
|---|---|---|
| **Safety design** | Code filters spoiler text; the model gets only a "withheld" note and calls a tool to confirm progress (over putting tagged spoiler chunks in the prompt) | The model never sees a fact before code releases it, so one bad generation can't leak it. *The model proposes, code decides* |
| **Data** | Fan-wiki chapter summaries (CC BY-SA) via the MediaWiki API (over scripts, subtitles or panels) | Reusable with attribution; reveal points come almost free from each chapter page |
| **Tagging** | Chapter tag + chapter→episode map + per-paragraph episode overrides (over hand-tagging both timelines) | Nearly as accurate for a fraction of the effort. The map points to the *last* episode, so errors over-block rather than spoil |
| **Retrieval** | Chroma with a metadata pre-filter, then `is_allowed()` re-checks every chunk; bge-base embeddings | One tested function is the only gatekeeper. bge-base finds boundary facts best (7/7 vs 4/7) |
| **Behaviors** | Six: answer, deflect, ask to confirm, tool call, ask for progress, "I don't know" | Asking at the boundary is friendlier than refusing; "I don't know" separates safe non-answers from hallucinations |
| **Tool guard** | Accept `update_progress` only for the exact unit the model just asked about | "Pretend I've seen it all" can't unlock anything |
| **Base model** | Qwen3-4B, bf16 LoRA (over Qwen2.5-7B) | Tied on quality; half the memory (no quantization needed to train) and 1.5× faster |
| **Training data** | Claude-generated questions; a "teacher" inside the real pipeline labels each turn from the prompt actually built; balanced mix (~280 per behavior) | Training prompts match serving exactly. If retrieval misses the answer, the label is "I don't know", never an unsupported answer |
| **Holdout** | Validation and ~15% of chapters (test) kept out of training | A correct test answer can't be memorization |
| **Evaluation** | Leaks split into retrieval / tool / memory; greedy decoding for every run; checkpoint chosen on the eval, not dev loss | Shows *why* something leaked; removes sampling noise from base-vs-LoRA comparisons |
| **Systems experiment** | bf16 vs 4-bit inference with the same adapter | Tests memory, speed, and whether the LoRA gain survives quantization |
| **Deployment** | FastAPI on a SageMaker `ml.g6.xlarge` (L4 24 GB); adapter committed to the repo | Real model behind a real API with no extra packaging |

## Outcome

- **LoRA vs base (validation):** behavior accuracy 0.49 → **0.84**, ask-to-confirm 0 → 7/7, deflect 0 → 10/11, 0 leaks.
- **Trade-off:** answer accuracy fell 0.93 → 0.67. Every miss was a safe one (asked or said "I don't know"); none leaked. Cause and fix are in [results.md](results.md).
- **4-bit:** 57% less memory, but slower, and the tool call breaks (4/4 → 1/4). Serve bf16.

## Limitations

- Small eval sets (37 validation turns, 15 test items): a few points is within noise.
- Training questions are synthetic; the test split is the check on that.
- "That's revealed later" still hints that something happens (refusal as a side channel); notes never carry counts or episode numbers for far-off facts.
