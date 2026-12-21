# spoiler-safe-rag

A lore assistant for a long-running anime/manga series that answers questions **using only what the user has already seen**.

Users give their progress as an anime episode, a manga chapter, or both. Retrieval is filtered to facts revealed at or before that point. A LoRA-tuned model answers safe questions, deflects spoilers, and asks the user to confirm before revealing facts at the edge of their progress.

> **Status:** early development. This is a final project for an LLM course.

## Getting started

### Prerequisites

- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended), or plain `pip`

### Clone

```bash
git clone https://github.com/pavanyenduri/spoiler-safe-rag.git
cd spoiler-safe-rag
```

### Install

With **uv**:

```bash
uv sync --extra dev --extra retrieval --extra serve
```

Or with **pip**:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,retrieval,serve]"
```

Extras: `retrieval` (Chroma), `serve` (FastAPI, uvicorn), `embeddings` (sentence-transformers), and `model` / `train` (PyTorch, transformers, PEFT; for the GPU machine).

### Run tests

```bash
uv run pytest              # with uv
pytest                     # with pip, inside the activated venv
```

## What runs today

| Component | Status | Location |
|---|---|---|
| Spoiler cutoff filter (`is_allowed`) | ✅ Tested | `src/spoiler_rag/retrieval/spoiler_filter.py` |
| Wiki collection (MediaWiki API), cleaning, episode map | ✅ Tested | `src/spoiler_rag/data/`, `annotations/episode_map.csv` |
| Chunking and automatic tagging | ✅ Tested | `src/spoiler_rag/data/corpus.py` |
| Chroma index, filtered retrieval, withheld notes | ✅ Tested | `src/spoiler_rag/retrieval/` |
| Prompt, tool schema, sampling regimes, model backends | ✅ Tested (with a stub model) | `src/spoiler_rag/model/` |
| Turn pipeline, tool-call guard, API endpoint | ✅ Tested (with a stub model) | `src/spoiler_rag/serving/` |
| Evaluation harness | ✅ Tested (with a stub model) | `src/spoiler_rag/eval/` |
| Base model baselines (Qwen3-4B, Qwen2.5-7B) | ✅ Run on validation | `outputs/eval/` (on the GPU machine) |
| Training data (teacher inside the real pipeline) | ✅ Tested | `src/spoiler_rag/train/`, `annotations/train/` |
| LoRA | ✅ Trained (`adapters/spoiler-lora-qwen3-4b`) | Test split: behavior accuracy 0.44 → 0.83, 0 leaks; answer accuracy 0.88 → 0.62. See [docs/results.md](docs/results.md) |
| Systems experiment: bf16 vs 4-bit inference | ✅ Run | 4-bit: −57% memory, slower, tool calls 4/4 → 1/4. See [docs/results.md](docs/results.md) |
| Deployment (FastAPI on SageMaker g6) + live demo | ✅ | [docs/deployment.md](docs/deployment.md), `scripts/demo.py` |

## Run the pipeline

**Step-by-step guide for a fresh clone (with or without a GPU): [local_run.md](local_run.md).**

```bash
# 1. Collect pages via the MediaWiki API (rate-limited) and write annotations/episode_map.csv
python scripts/collect_wiki.py --chapters 1-149 --episodes 1-96
# 2. Chunk and tag  -> data/processed/chunks.jsonl
python scripts/build_corpus.py
# 3. Embed into Chroma  -> data/index   (hashing = smoke test; for real: SSR_EMBEDDER=st:BAAI/bge-base-en-v1.5)
python scripts/build_index.py
# 4. Evaluate  -> outputs/eval/<name>/{metrics.json,records.jsonl}
python scripts/run_eval.py --items annotations/eval/examples.jsonl --out outputs/eval/smoke
# 5. Build the training set  -> data/train/{train,dev}.jsonl (needs the real embedder)
python scripts/check_train_questions.py annotations/train/questions/*.jsonl
SSR_EMBEDDER=st:BAAI/bge-base-en-v1.5 python scripts/build_train_set.py --questions annotations/train/questions/*.jsonl
# 6. LoRA (GPU): --check renders the chat template and token lengths only; then train
python scripts/train_lora.py --check
python scripts/train_lora.py --out outputs/lora/run1
#    evaluate an adapter (greedy answers for eval, D34)
SSR_BACKEND=hf SSR_MODEL_ID=Qwen/Qwen3-4B SSR_CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}' \
  SSR_ADAPTER=outputs/lora/run1/final SSR_GREEDY=1 python scripts/run_eval.py --items annotations/eval/validation.jsonl --out outputs/eval/lora
# 7. Serve the API on http://127.0.0.1:8000 (docs at /docs)
python scripts/serve.py
```

By default these use a rule-based stub model (`SSR_BACKEND=rule`). On the GPU machine, set `SSR_BACKEND=hf SSR_MODEL_ID=<model>`. All settings are listed in `src/spoiler_rag/serving/factory.py`. See [docs/pipeline.md](docs/pipeline.md), [docs/data.md](docs/data.md) and [docs/training-data.md](docs/training-data.md). The trained adapter and its model card are in [adapters/spoiler-lora-qwen3-4b/](adapters/spoiler-lora-qwen3-4b/). Results (base vs. LoRA, bf16 vs. 4-bit): [docs/results.md](docs/results.md). Deployment and the live demo: [docs/deployment.md](docs/deployment.md). **Key decisions and trade-offs: [docs/action-plan.md](docs/action-plan.md).**

## Project layout

```
spoiler-safe-rag/
├── src/spoiler_rag/
│   ├── data/        # collect wiki pages, clean, tag facts
│   ├── retrieval/   # chunking, embeddings, vector index, spoiler filter
│   ├── model/       # prompts, tool schema, LoRA loading
│   ├── serving/     # API endpoint and tool-call loop
│   ├── eval/        # metrics
│   └── train/       # training-data construction (holdout, teacher, balancing)
├── annotations/     # committed artifacts: episode map, overrides, eval items, splits, training questions
├── scripts/         # entry points: collect, build corpus/index, evaluate, serve
├── configs/         # experiment configs
├── tests/           # pytest suite
├── adapters/        # trained LoRA adapter + model card
├── docs/            # technical documentation
└── pyproject.toml
```

`data/`, `models/` and `outputs/` are gitignored; the dataset is published separately on Hugging Face.

## Planned components

- **Data**: fan-wiki text (images and quoted dialogue removed), tagged by first chapter revealed and mapped to episodes
- **Retrieval**: vector search with a metadata filter for spoiler cutoffs
- **Model**: LoRA fine-tune that answers, deflects, or confirms progress via a tool call
- **Serving**: API endpoint for inference
- **Evaluation**: spoiler-leak rate, answer accuracy, ask precision/recall, tool-call correctness

## Licensing

- **Code**: [MIT](LICENSE)
- **Dataset**: CC BY-SA (inherited from the source wiki); published separately with a dataset card

## Disclaimer

Unofficial fan project. Not affiliated with or endorsed by the series' creators, publishers or studios. All trademarks belong to their respective owners.
