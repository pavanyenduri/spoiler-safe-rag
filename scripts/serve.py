"""Run the API: python scripts/serve.py [--host 0.0.0.0] [--port 8000]

Configure with SSR_* environment variables (spoiler_rag/serving/factory.py), e.g. on the GPU space:
    SSR_BACKEND=hf SSR_MODEL_ID=<base model> SSR_ADAPTER=models/lora SSR_EMBEDDER=st:<embedder> \
        python scripts/serve.py
"""

from __future__ import annotations

import argparse

import uvicorn

from spoiler_rag.serving.api import create_app
from spoiler_rag.serving.factory import build_pipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run(create_app(build_pipeline()), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
