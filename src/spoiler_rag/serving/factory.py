"""Build the pipeline from settings (environment variables), shared by the API, eval and scripts.

    SSR_EPISODE_MAP   annotations/episode_map.csv
    SSR_CHUNKS        data/processed/chunks.jsonl
    SSR_INDEX_PATH    data/index            (Chroma persistent dir)
    SSR_EMBEDDER      hashing | st:<sentence-transformers model id>
    SSR_QUERY_PREFIX  query instruction for the embedder; unset = automatic (the documented one for
                      BAAI/bge-*-en-v1.5, none otherwise); set to "" to force none
    SSR_BACKEND       rule | hf
    SSR_MODEL_ID      base model id (hf backend)
    SSR_ADAPTER       LoRA adapter path (optional, hf backend)
    SSR_LOAD_4BIT     1 to load the base model in 4-bit (QLoRA-style)
    SSR_CHAT_TEMPLATE_KWARGS  JSON passed to apply_chat_template, e.g. '{"enable_thinking": false}' for Qwen3
    SSR_TOP_K         chunks in context, and the depth for "next" notes (default 5)
    SSR_NOTE_MARGIN   "later" note only if it beats the best allowed score by this (default 0.01, D28)
    SSR_NOTE_DEPTH    how deep "later" notes are looked for (default 30)
    SSR_PREFILTER     1 (default) to pre-filter in Chroma, 0 for post-filter only
    SSR_GREEDY        1 to decode answers greedily (eval only, D34); default 0 = ANSWER sampling
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from spoiler_rag.data.episode_map import chapter_to_episode, load_csv
from spoiler_rag.retrieval.embedder import Embedder, HashingEmbedder
from spoiler_rag.retrieval.index import ChromaIndex
from spoiler_rag.retrieval.retrieve import Retriever


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    episode_map: str = field(default_factory=lambda: _env("SSR_EPISODE_MAP", "annotations/episode_map.csv"))
    chunks: str = field(default_factory=lambda: _env("SSR_CHUNKS", "data/processed/chunks.jsonl"))
    index_path: str = field(default_factory=lambda: _env("SSR_INDEX_PATH", "data/index"))
    embedder: str = field(default_factory=lambda: _env("SSR_EMBEDDER", "hashing"))
    query_prefix: str | None = field(default_factory=lambda: os.environ.get("SSR_QUERY_PREFIX"))  # None = auto
    backend: str = field(default_factory=lambda: _env("SSR_BACKEND", "rule"))
    model_id: str = field(default_factory=lambda: _env("SSR_MODEL_ID", ""))
    adapter: str = field(default_factory=lambda: _env("SSR_ADAPTER", ""))
    load_4bit: bool = field(default_factory=lambda: _env("SSR_LOAD_4BIT", "0") == "1")
    chat_template_kwargs: dict = field(default_factory=lambda: json.loads(_env("SSR_CHAT_TEMPLATE_KWARGS", "{}")))
    top_k: int = field(default_factory=lambda: int(_env("SSR_TOP_K", "5")))
    prefilter: bool = field(default_factory=lambda: _env("SSR_PREFILTER", "1") == "1")
    note_margin: float = field(default_factory=lambda: float(_env("SSR_NOTE_MARGIN", "0.01")))
    note_depth: int = field(default_factory=lambda: int(_env("SSR_NOTE_DEPTH", "30")))
    greedy: bool = field(default_factory=lambda: _env("SSR_GREEDY", "0") == "1")


BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def default_query_prefix(spec: str) -> str:
    """The query instruction a model's card documents (only bge v1.5 English models so far)."""
    model = spec[3:] if spec.startswith("st:") else ""
    return BGE_QUERY_PREFIX if model.startswith("BAAI/bge-") and model.endswith("-en-v1.5") else ""


def make_embedder(spec: str, query_prefix: str | None = None) -> Embedder:
    if query_prefix is None:
        query_prefix = default_query_prefix(spec)
    if spec == "hashing":
        return HashingEmbedder()
    if spec.startswith("st:"):
        from spoiler_rag.retrieval.embedder import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(spec[3:], query_prefix=query_prefix)
    raise ValueError(f"unknown embedder spec {spec!r} (use 'hashing' or 'st:<model id>')")


def make_index(s: Settings) -> ChromaIndex:
    ch2ep = chapter_to_episode(load_csv(s.episode_map))
    return ChromaIndex(make_embedder(s.embedder, s.query_prefix), ch2ep, path=s.index_path)


def make_backend(s: Settings):
    if s.backend == "rule":
        from spoiler_rag.model.backends import RuleBasedBackend

        return RuleBasedBackend()
    if s.backend == "hf":
        from spoiler_rag.model.backends import HFBackend

        if not s.model_id:
            raise ValueError("SSR_MODEL_ID is required for the hf backend")
        return HFBackend(s.model_id, adapter_path=s.adapter or None, load_in_4bit=s.load_4bit,
                         chat_template_kwargs=s.chat_template_kwargs)
    raise ValueError(f"unknown backend {s.backend!r}")


def make_retriever(s: Settings, index: ChromaIndex) -> Retriever:
    """The serving retrieval settings; training-data construction uses the same ones."""
    return Retriever(index, k=s.top_k, prefilter=s.prefilter, note_depth=s.note_depth, later_margin=s.note_margin)


def build_pipeline(s: Settings | None = None):
    from spoiler_rag.serving.pipeline import Pipeline

    s = s or Settings()
    index = make_index(s)
    if len(index) == 0:
        raise RuntimeError(f"index at {s.index_path} is empty; run scripts/build_index.py first")
    from spoiler_rag.model.sampling import ANSWER, GREEDY_ANSWER

    return Pipeline(make_retriever(s, index), make_backend(s), answer=GREEDY_ANSWER if s.greedy else ANSWER)
