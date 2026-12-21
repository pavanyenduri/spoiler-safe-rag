"""Embed data/processed/chunks.jsonl into the Chroma index (Step 4).

    python scripts/build_index.py                                   # hashing embedder (smoke test)
    SSR_EMBEDDER=st:<model id> python scripts/build_index.py        # real embedder

Settings come from the SSR_* environment variables (see spoiler_rag/serving/factory.py).
Rebuilding with a different embedder needs a fresh SSR_INDEX_PATH (the index refuses to mix).
"""

from __future__ import annotations

import time

from spoiler_rag.data.corpus import read_jsonl
from spoiler_rag.serving.factory import Settings, make_index


def main() -> None:
    s = Settings()
    chunks = read_jsonl(s.chunks)
    index = make_index(s)
    t0 = time.perf_counter()
    index.add(chunks)
    print(f"indexed {len(index)} chunks with {s.embedder} into {s.index_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
