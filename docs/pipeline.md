# Inference pipeline, API and sampling

## One turn

```
user message + progress (+ pending confirmation)
  → retrieve: Chroma search, pre-filtered by metadata, over-fetch ×4
  → is_allowed() re-check of every chunk                    (the only gate for spoiler text)
  → unfiltered search: relevant disallowed hits → withheld notes  (no text; "next" notes carry a reveal point)
  → prompt: rules + progress + allowed chunks + withheld notes
  → model → answer | deflect | ask-to-confirm | ask-for-progress | update_progress(...)
  → if tool call: guard → progress update → re-retrieve → model answers
```

Code: `serving/pipeline.py` (turn logic), `retrieval/retrieve.py`, `model/prompts.py`, `serving/guard.py`.

### Embedder

`BAAI/bge-base-en-v1.5` (D27), set with `SSR_EMBEDDER=st:BAAI/bge-base-en-v1.5`. Its query instruction is applied automatically; set `SSR_QUERY_PREFIX` to override it. Compared on validation with MiniLM-L6 and bge-small:

- All three found the allowed answer chunk equally often (14/15).
- bge-base ranked the *withheld* gold chunk much better. It was in the top 5 for all 7 next-unit items; the others managed 4/7.

That is what the withheld notes depend on. Its cost is small for 626 chunks: a 438 MB model and a 3.5 s index build. The index records its embedder, and mixing embedders is refused.

### Withheld notes and boundary facts

A second, unfiltered search finds disallowed chunks that are relevant to the question. Each kind of note has its own relevance rule:

- **next**: the fact is revealed in the unit right after the user's progress (`episode + 1` or `chapter + 1`, D23). The note says which unit, so the model can ask "have you finished episode X?". `retrieval/boundary.py` proposes that unit and checks the proposal with `is_allowed()`. **Rule:** any next-unit chunk in the unfiltered top-k (`SSR_TOP_K`, default 5).
- **later**: the fact is further ahead. The note says only "later", so a deflection reveals as little as possible about where a big event happens. **Rule:** only if the chunk scores at least the best allowed chunk's score plus a margin (`SSR_NOTE_MARGIN`, default 0.01), looking up to `SSR_NOTE_DEPTH` (default 30) deep. With no allowed chunk at all, every later chunk in that depth counts.

Why two rules (D28, measured with `scripts/diagnose_notes.py` on validation):

- A boundary fact usually continues a story the user has already seen, so a chunk they've seen often scores higher than it does. A margin rule would drop most of these notes, so "next" uses the top-k for recall.
- A spurious "that's revealed later" on an answerable question is the worst failure. With plain top-k, loosely related later chunks reached the top 5 on most answerable items, so "later" uses the margin for precision.

Notes are **presence only**: the prompt says "relevant fact(s)", never how many. Counts are noisy under these rules, and they would widen the refusal side channel.

### Confirmation and the tool-call guard

After a turn whose context contained "next" notes, a confirmation becomes **pending** for the next user turn. On that turn:

1. Retrieval uses the **original question**, so the model sees the same note it asked about.
2. If the model calls `update_progress`, the guard (`serving/guard.py`) accepts it only if `finished` is true and the resulting progress is **exactly one of the pending unlock points**. An unsolicited call, a skipped-ahead unit, a backwards move or a malformed argument is rejected and logged. The model is told the call failed.
3. When a call is accepted, progress advances, retrieval re-runs under the new progress, and the model answers. The tool result repeats the original question (`"next_step": "Answer the user's original question: …"`). The user's last message is only "yes, I finished it", and without the question in the tool result Qwen3-4B acknowledged the update and stopped.

### The prompt

`model/prompts.py`. The rules are plain instructions, checked in a fixed order: unknown progress → ask; CONTEXT answers → answer; a "next" note → ask to confirm; a "later" note → deflect; otherwise "I don't have that information" (judged as `dont_know`, a sixth label, so a safe non-answer isn't counted as an answer). Each non-answer behavior has one example phrasing, and a test checks that the eval judge recognizes each one. An earlier version labeled the rules ("DEFLECT: …"), and the base model copied those labels into its replies. The eval flags any reply that repeats the scaffolding ("CONTEXT", "WITHHELD", the instructions) as `prompt_echo`. The flag is separate from the behavior label: the record still shows what the model tried to do, but an echoing turn never counts as correct, and the confusion matrix lists it as e.g. `deflect+echo`. Training data must use this exact prompt (`build_messages()`).
4. If the model makes no tool call (the user said no, or changed the subject), the message is re-run as a normal turn.

## Sampling (two regimes, `model/sampling.py`)

| Regime | When | Settings | Why |
|---|---|---|---|
| `tool` | The turn right after a confirm question, the only turn on which a tool call can be accepted | Greedy (temperature 0), 128 new tokens | Tool arguments must be exact; sampling noise means wrong episode numbers |
| `answer` | Every other generation, including the answer after a tool call | Temperature 0.7, top-p 0.9, repetition penalty 1.05, 384 new tokens | Natural, non-repetitive prose |

**Eval decoding (D34):** eval runs set `SSR_GREEDY=1`, which makes the `answer` regime greedy (same 384 tokens and repetition penalty). One run per model is then deterministic, so base vs. LoRA differences aren't sampling noise (at temperature 0.7, a rerun on the 37 validation turns moved by 2–3 turns). Trade-off: eval measures greedy answers, while serving samples at 0.7.

The pipeline knows which regime applies **before** generating, because it knows whether a confirmation is pending. The response's `regime` field records it (`answer`, `tool+answer`, `tool->answer`).

## API (`serving/api.py`, FastAPI)

`POST /chat`

```json
{"message": "What does the grimoire hide?",
 "conversation": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}],
 "progress": {"episode": 32, "chapter": null},
 "pending": null}
```

Response:

```json
{"reply": "That's revealed in episode 33. Have you finished it?",
 "progress": {"episode": 32, "chapter": null},
 "pending": {"query": "What does the grimoire hide?", "unlocks": [{"episode": 33, "chapter": null}]},
 "regime": "answer",
 "tool_calls": [],
 "sources": [{"id": "ch045-p03", "title": "Chapter 45", "source_page": "https://…?oldid=…"}],
 "withheld": {"next": true, "later": false}}
```

The API is **stateless**: the client sends back `progress` and `pending` from the previous response. Forging them only spoils the forger, because progress is the user's own claim. `GET /health` returns the chunk count. Interactive docs are at `/docs`.

Run it with `python scripts/serve.py`. Configure it with the `SSR_*` environment variables (`serving/factory.py`).

## Model backends (`model/backends.py`)

- `HFBackend`: a Hugging Face model with an optional LoRA adapter and optional 4-bit loading. Prompts go through `tokenizer.apply_chat_template(messages, tools=[UPDATE_PROGRESS_TOOL])`, the same path training will use. It parses Hermes-style `<tool_call>` output (Qwen family). Like vLLM's Hermes parser, it accepts a call whose closing tag is wrong or missing (Qwen2.5-7B writes `<tool_call>{...}<tool_call>`), but never guesses at malformed JSON. Other model families need their own parser.
- `RuleBasedBackend`: a deterministic stub that follows the five behaviors from the structured prompt, so everything runs without a GPU. It is not a reported baseline.
