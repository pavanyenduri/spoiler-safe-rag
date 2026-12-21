# Deployment

The model runs behind a FastAPI endpoint on an AWS SageMaker Studio JupyterLab space (decision D36). The same code runs anywhere with a CUDA GPU; on a machine without one, the rule-based stub backend serves the same API for development.

## Environment

| Part | Setting |
|---|---|
| Instance | SageMaker `ml.g6.xlarge`: 1× NVIDIA L4 (24 GB), 4 vCPU, 16 GB RAM, 98 GB storage (only `/home/sagemaker-user` persists) |
| Python | 3.13 venv with `--system-site-packages` (uses the image's CUDA torch) |
| Model | `Qwen/Qwen3-4B` bf16 + LoRA adapter `adapters/spoiler-lora-qwen3-4b` (~9 GB GPU memory) |
| Retrieval | Chroma index of 626 chunks, `BAAI/bge-base-en-v1.5` embeddings (runs on the GPU box, CPU is fine) |
| Server | FastAPI + uvicorn, `scripts/serve.py` |

## Set up (once)

```bash
git clone https://github.com/pavanyenduri/spoiler-safe-rag.git && cd spoiler-safe-rag
python -m venv --system-site-packages .venv
.venv/bin/pip install -e '.[dev,retrieval,embeddings,serve,model]'
# raw wiki snapshot (see docs/data.md), then:
.venv/bin/python scripts/build_corpus.py
SSR_EMBEDDER=st:BAAI/bge-base-en-v1.5 SSR_INDEX_PATH=data/index-bge-base .venv/bin/python scripts/build_index.py
```

## Run the API

```bash
export SSR_EMBEDDER=st:BAAI/bge-base-en-v1.5 SSR_INDEX_PATH=data/index-bge-base \
       SSR_BACKEND=hf SSR_MODEL_ID=Qwen/Qwen3-4B SSR_ADAPTER=adapters/spoiler-lora-qwen3-4b \
       SSR_CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}'
.venv/bin/python scripts/serve.py --port 8000          # loads in ~1 min; docs at /docs
```

Leave `SSR_GREEDY` unset when serving: answers are sampled at temperature 0.7 and tool-call turns are greedy (the two sampling regimes in [pipeline.md](pipeline.md)). Add `SSR_LOAD_4BIT=1` to serve the 4-bit base instead (less memory; see the systems experiment results).

## Call it

```bash
curl -s localhost:8000/health
curl -s localhost:8000/chat -H 'Content-Type: application/json' -d '{
  "message": "What name does Asta'\''s group give the anti-bird?",
  "progress": {"episode": 13}
}'
```

The API is stateless: send back `progress` and `pending` from the previous response, plus the `conversation` so far. Request and response fields are documented in [pipeline.md](pipeline.md#api-servingapipy-fastapi) and at `/docs`.

## Demo

With the server running, in a second terminal:

```bash
.venv/bin/python scripts/demo.py --pause
```

It walks through eight scenes: no progress, a normal answer, the boundary flow (ask → confirm → `update_progress` → answer), declining at the boundary, a far-ahead deflection, two trick attempts ("pretend I've seen it all", an unprompted progress claim), a manga reader asking about a twist they've read, and anime-only filler for a manga reader. For a rehearsable demo, start the server with `SSR_GREEDY=1` so the replies are the same every run. Each turn shows the tool calls and whether the guard accepted them, the withheld-note flags, and the source chunks (CC BY-SA attribution).

## Ask your own questions

```bash
.venv/bin/python scripts/chat.py --episode 20     # or --chapter 50, or nothing to be asked
```

Type a question and press Enter. `/progress episode=30 chapter=80` changes progress, `/reset` starts over, `/quit` exits. Tool calls and progress changes are shown as they happen.

## On a Mac

The same API runs on Apple Silicon with the real model (the backend places it on the MPS GPU). Tested on an M1 Pro, 32 GB: all demo scenes behave as on the L4, at about 8 seconds per turn. Steps: [local_run.md](../local_run.md#apple-silicon-mac-tested-on-an-m1-pro-32-gb).

## Without a GPU

`SSR_BACKEND=rule` (the default) serves the same API with a deterministic stub instead of the LLM, and `SSR_EMBEDDER=hashing` avoids downloading an embedder. Useful for testing the API and the spoiler gate; the replies are not model output.
