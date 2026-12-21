"""Text embedders. The real model is an open decision (decision_steps §14 #4), so it's pluggable.

`HashingEmbedder` is deterministic and dependency-free: good for tests and smoke runs,
useless for real semantic retrieval.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Bag-of-words feature hashing, L2-normalized."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            h = int.from_bytes(hashlib.md5(token.encode()).digest()[:8], "little")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class SentenceTransformerEmbedder:
    """Any sentence-transformers model, e.g. "BAAI/bge-small-en-v1.5".

    Some models expect an instruction prefix on queries only (bge, e5); pass it as `query_prefix`.
    """

    def __init__(self, model_name: str, query_prefix: str = "", device: str | None = None):
        from sentence_transformers import SentenceTransformer  # optional dependency: [embeddings]

        self.name = model_name
        self.query_prefix = query_prefix
        self._model = SentenceTransformer(model_name, device=device)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, normalize_embeddings=True, batch_size=64).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._model.encode([self.query_prefix + text], normalize_embeddings=True)[0].tolist()
