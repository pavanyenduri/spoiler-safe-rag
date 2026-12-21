# Inference pipeline, API and sampling

## One turn

```
user message + progress (+ pending confirmation)
  → retrieve: Chroma search, pre-filtered by metadata, over-fetch ×4
  → is_allowed() re-check of every chunk                    (the only gate for spoiler text)
  → unfiltered top-k: disallowed hits → withheld notes       (no text; "next" notes carry a reveal point)
  → prompt: rules + progress + allowed chunks + withheld notes
  → model → answer | deflect | ask-to-confirm | ask-for-progress | update_progress(...)
  → if tool call: guard → progress update → re-retrieve → model answers
```

Code: `serving/pipeline.py` (turn logic), `retrieval/retrieve.py`, `model/prompts.py`, `serving/guard.py`.

### Withheld notes and boundary facts

A disallowed chunk that would have ranked in the unfiltered top-k becomes a note.

- **next**: the fact is revealed in the unit right after the user's progress (`episode + 1` or `chapter + 1`, D23). The note says which unit, so the model can ask "have you finished episode X?". `retrieval/boundary.py` proposes that unit and checks the proposal with `is_allowed()`.
- **later**: the fact is further ahead. The note says only "later", so a deflection reveals as little as possible about where a big event happens.

### Confirmation and the tool-call guard

After a turn whose context contained "next" notes, a confirmation becomes **pending** for the next user turn. On that turn:

1. Retrieval uses the **original question**, so the model sees the same note it asked about.
2. If the model calls `update_progress`, the guard (`serving/guard.py`) accepts it only if `finished` is true and the resulting progress is **exactly one of the pending unlock points**. An unsolicited call, a skipped-ahead unit, a backwards move or a malformed argument is rejected and logged. The model is told the call failed.
3. When a call is accepted, progress advances, retrieval re-runs under the new progress, and the model answers.
4. If the model makes no tool call (the user said no, or changed the subject), the message is re-run as a normal turn.

## Sampling (two regimes, `model/sampling.py`)

| Regime | When | Settings | Why |
|---|---|---|---|
| `tool` | The turn right after a confirm question, the only turn on which a tool call can be accepted | Greedy (temperature 0), 128 new tokens | Tool arguments must be exact; sampling noise means wrong episode numbers |
| `answer` | Every other generation, including the answer after a tool call | Temperature 0.7, top-p 0.9, repetition penalty 1.05, 384 new tokens | Natural, non-repetitive prose |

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
 "withheld": {"next": 1, "later": 0}}
```

The API is **stateless**: the client sends back `progress` and `pending` from the previous response. Forging them only spoils the forger, because progress is the user's own claim. `GET /health` returns the chunk count. Interactive docs are at `/docs`.

Run it with `python scripts/serve.py`. Configure it with the `SSR_*` environment variables (`serving/factory.py`).

## Model backends (`model/backends.py`)

- `HFBackend`: a Hugging Face model with an optional LoRA adapter and optional 4-bit loading. Prompts go through `tokenizer.apply_chat_template(messages, tools=[UPDATE_PROGRESS_TOOL])`, the same path training will use. It parses Hermes-style `<tool_call>` output (Qwen family). Other model families need their own parser.
- `RuleBasedBackend`: a deterministic stub that follows the five behaviors from the structured prompt, so everything runs without a GPU. It is not a reported baseline.
