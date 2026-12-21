# Run it locally

This guide takes you from a fresh clone to a running assistant. There are two ways to run it:

| Path | Needs | What you get | Time |
|---|---|---|---|
| **A. No GPU** (any laptop) | Python 3.12, ~2 GB disk | The full pipeline, spoiler filter, API and demo, with a rule-based stub instead of the LLM | ~20 min |
| **B. Real model** | NVIDIA GPU with ≥ 16 GB (tested on an L4 24 GB), ~15 GB disk | Qwen3-4B + the trained LoRA adapter behind the API, as in the results | ~30 min |

An Apple Silicon variant of B is at the end; it hasn't been tested.

> Unofficial fan project. Not affiliated with or endorsed by the series' creators, publishers or studios. Spoiler warning: the data covers *Black Clover* chapters 1–149 and episodes 1–96.

## 1. Clone and install

```bash
git clone https://github.com/pavanyenduri/spoiler-safe-rag.git
cd spoiler-safe-rag
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev,retrieval,embeddings,serve]'
.venv/bin/python -m pytest -q          # expect 275 passed
```

Use Python 3.10–3.12. Newer versions may lack wheels for `chromadb`. The repo is private, so you need collaborator access to clone it.

## 2. Get the data

The wiki text isn't stored in git (it's CC BY-SA and goes to `data/`, which is gitignored). Collect it through the MediaWiki API:

```bash
.venv/bin/python scripts/collect_wiki.py --chapters 1-149 --episodes 1-96
```

This fetches 245 pages with a 1.5-second pause between requests, so it takes about 10 minutes. It writes `data/raw/` and refreshes `annotations/episode_map.csv`.

**Reproducibility note:** this fetches the pages' *current* revisions. The reported results used a snapshot from 2026-12-20, whose revision ids are in `data/raw/snapshot.json` on the original machine. If the wiki has been edited since, a few chunks can differ, so the eval items' `gold_chunks` and the numbers in [docs/results.md](docs/results.md) may not match exactly. Check with `git diff annotations/episode_map.csv`: no diff means the episode map is unchanged.

## 3. Build the corpus and the index

```bash
.venv/bin/python scripts/build_corpus.py          # -> data/processed/chunks.jsonl (expect 626 chunks)
```

Then build one of the two indexes:

```bash
# quick (no download, weaker retrieval): fine for path A
.venv/bin/python scripts/build_index.py

# the real one used for every reported result (downloads a 438 MB embedder)
SSR_EMBEDDER=st:BAAI/bge-base-en-v1.5 SSR_INDEX_PATH=data/index-bge-base \
  .venv/bin/python scripts/build_index.py
```

## 4A. No GPU: stub model

The default backend (`SSR_BACKEND=rule`) is a deterministic stub that follows the system prompt's rules. Its "answers" are pasted chunk text, not model output, but everything around the model is real: retrieval, the spoiler filter, withheld notes, the tool-call guard and the API.

```bash
# eval on validation (metrics.json + records.jsonl)
.venv/bin/python scripts/run_eval.py --items annotations/eval/validation.jsonl --out outputs/eval/local-rule

# API on http://127.0.0.1:8000 (interactive docs at /docs)
.venv/bin/python scripts/serve.py --port 8000
```

In a second terminal, run the scripted demo or ask your own questions:

```bash
cd spoiler-safe-rag && .venv/bin/python scripts/demo.py
.venv/bin/python scripts/chat.py --episode 20
```

To use the bge-base index here too, prefix both commands with `SSR_EMBEDDER=st:BAAI/bge-base-en-v1.5 SSR_INDEX_PATH=data/index-bge-base`.

## 4B. Real model on an NVIDIA GPU

Install the model stack and set the settings once per terminal:

```bash
.venv/bin/pip install -e '.[model]'      # torch, transformers, accelerate, peft, bitsandbytes
export SSR_EMBEDDER=st:BAAI/bge-base-en-v1.5 SSR_INDEX_PATH=data/index-bge-base \
       SSR_BACKEND=hf SSR_MODEL_ID=Qwen/Qwen3-4B \
       SSR_ADAPTER=adapters/spoiler-lora-qwen3-4b \
       SSR_CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}' \
       SSR_GREEDY=1
```

- `SSR_ADAPTER` points at the trained LoRA committed in this repo. Unset it to run the base model.
- `SSR_GREEDY=1` uses greedy answers, as in the eval, so replies are the same every run. Unset it for normal serving (answers sampled at temperature 0.7).
- The first run downloads Qwen3-4B (~8 GB) from Hugging Face. The "unauthenticated requests" warning is harmless.

**Serve and demo** (the model loads in about a minute and uses ~9 GB of GPU memory):

```bash
.venv/bin/python scripts/serve.py --port 8000
# second terminal (same exports not needed, it only calls the API):
.venv/bin/python scripts/demo.py --pause       # scripted scenes, Enter between them
.venv/bin/python scripts/chat.py --episode 20  # or ask your own questions
```

In `chat.py`, type a question and press Enter. `/progress episode=30 chapter=80` changes how far you are, `/reset` starts a new conversation, `/quit` exits.

**Reproduce the results** (~10 minutes per run):

```bash
.venv/bin/python scripts/run_eval.py --items annotations/eval/test.jsonl --out outputs/eval/test-lora
SSR_ADAPTER= .venv/bin/python scripts/run_eval.py --items annotations/eval/test.jsonl --out outputs/eval/test-base
.venv/bin/python scripts/compare_runs.py outputs/eval/test-base outputs/eval/test-lora --confusion
```

Swap `test.jsonl` for `validation.jsonl` for the validation numbers. Add `SSR_LOAD_4BIT=1` for the 4-bit systems experiment.

**Retrain the adapter (optional, ~35 min on an L4):**

```bash
.venv/bin/pip install -e '.[train]'
.venv/bin/python scripts/build_train_set.py --questions annotations/train/questions/*.jsonl --out data/train
.venv/bin/python scripts/train_lora.py --check        # renders the chat template; no GPU needed
.venv/bin/python scripts/train_lora.py --out outputs/lora/run1
```

`build_train_set.py` uses the `SSR_EMBEDDER` exported above. Pick a checkpoint by evaluating each `outputs/lora/run1/checkpoint-*` with `SSR_ADAPTER=<dir>`. The committed adapter is checkpoint 99.

## Apple Silicon Mac (untested)

Qwen3-4B in bf16 needs about 9 GB, so a Mac with 16 GB or more of unified memory may run path B on the GPU through PyTorch's MPS backend. **This hasn't been tested.** Notes:

- Install the model stack without `bitsandbytes` (it's CUDA-only, and only needed for `SSR_LOAD_4BIT=1`):
  ```bash
  .venv/bin/pip install torch transformers accelerate peft
  ```
- Use the same exports as 4B, without `SSR_LOAD_4BIT`.
- Expect generation to be several times slower than on the L4, so the demo takes a few minutes.
- If loading fails on MPS, the stub path (4A) still demonstrates everything except the model's own replies.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Connection refused` from `demo.py` | The server is still loading; wait for `Uvicorn running`, then rerun |
| `UnicodeDecodeError` in `build_corpus.py` | macOS `._*` files from a copied archive: `find data/raw -name '._*' -delete` |
| `index ... is empty` | Build the index (step 3) with the same `SSR_EMBEDDER` and `SSR_INDEX_PATH` you run with |
| `address already in use` | Another server is on port 8000: use `--port 8001` and `demo.py --url http://127.0.0.1:8001` |
| CUDA out of memory | Stop other GPU processes (`nvidia-smi`); for less memory use `SSR_LOAD_4BIT=1` (worse quality, see results) |

All settings and their defaults are listed at the top of `src/spoiler_rag/serving/factory.py`.
