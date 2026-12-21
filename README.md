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

With **uv** (creates `.venv/` and installs the project plus dev tools):

```bash
uv sync --extra dev
```

Or with **pip**:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### Run tests

```bash
uv run pytest              # with uv
pytest                     # with pip, inside the activated venv
```

Expected output: all tests pass (currently the spoiler cutoff filter suite).

## What runs today

| Component | Status | Location |
|---|---|---|
| Spoiler cutoff filter (`is_allowed`) | ✅ Implemented and tested | `src/spoiler_rag/retrieval/spoiler_filter.py` |
| Wiki data collection and tagging | ⏳ Planned | `src/spoiler_rag/data/` |
| Vector index and filtered retrieval | ⏳ Planned | `src/spoiler_rag/retrieval/` |
| LoRA model and tool calling | ⏳ Planned | `src/spoiler_rag/model/` |
| API endpoint | ⏳ Planned | `src/spoiler_rag/serving/` |
| Evaluation harness | ⏳ Planned | `src/spoiler_rag/eval/` |

Run instructions for each component will be added here as it's built.

## Project layout

```
spoiler-safe-rag/
├── src/spoiler_rag/
│   ├── data/        # collect wiki pages, clean, tag facts
│   ├── retrieval/   # chunking, embeddings, vector index, spoiler filter
│   ├── model/       # prompts, tool schema, LoRA loading
│   ├── serving/     # API endpoint and tool-call loop
│   └── eval/        # metrics
├── scripts/         # entry-point scripts (build index, train, evaluate)
├── configs/         # experiment configs
├── tests/           # pytest suite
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
