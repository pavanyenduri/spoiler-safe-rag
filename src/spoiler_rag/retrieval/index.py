"""Chroma vector index over tagged chunks (decision D22).

Chroma can't store null metadata, so the index stores derived integer fields with a sentinel:
    first_chapter   chapter, or NEVER for filler
    first_episode   first_episode(chunk), or NEVER if never animated (CUT / not in map)
    is_filler       bool
plus `episode_override` as a string ("", "CUT" or "60") so the original Chunk can be rebuilt
exactly and re-checked with `is_allowed()`.

`prefilter_where()` is a speed and recall aid only: it narrows the HNSW search to chunks that
can possibly pass. It must never exclude a chunk that `is_allowed()` accepts. That property is
tested exhaustively in tests/test_retrieval.py, and every result is re-checked downstream.
"""

from __future__ import annotations

from dataclasses import dataclass

from spoiler_rag.data.corpus import CorpusChunk
from spoiler_rag.retrieval.embedder import Embedder
from spoiler_rag.retrieval.spoiler_filter import CUT, ChapterToEpisode, Chunk, UserProgress, first_episode

NEVER = 1_000_000  # sentinel: "no chapter" / "never animated"
BLOCK_ALL = "BLOCK_ALL"


@dataclass(frozen=True)
class ScoredChunk:
    item: CorpusChunk
    score: float  # cosine similarity, higher is closer


def _metadata(c: CorpusChunk, chapter_to_episode: ChapterToEpisode) -> dict:
    ep = first_episode(c.chunk, chapter_to_episode)
    override = c.chunk.episode_override
    return {
        "title": c.title,
        "source_page": c.chunk.source_page,
        "first_chapter": c.chunk.first_chapter if c.chunk.first_chapter is not None else NEVER,
        "first_episode": ep if ep is not None else NEVER,
        "is_filler": c.chunk.is_filler,
        "episode_override": "" if override is None else str(override),
    }


def _from_metadata(chunk_id: str, text: str, md: dict) -> CorpusChunk:
    raw = md["episode_override"]
    override = None if raw == "" else CUT if raw == CUT else int(raw)
    return CorpusChunk(chunk_id, md["title"], Chunk(
        text=text,
        source_page=md["source_page"],
        first_chapter=None if md["first_chapter"] == NEVER else md["first_chapter"],
        episode_override=override,
    ))


def prefilter_where(progress: UserProgress) -> dict | str:
    """Chroma `where` clause that is a superset of is_allowed() for this progress."""
    clauses = []
    if progress.chapter is not None:
        clauses.append({"first_chapter": {"$lte": progress.chapter}})  # filler has NEVER, so excluded
        if progress.episode is None:
            clauses.append({"is_filler": True})  # D10: filler allowed for manga-only readers
    if progress.episode is not None:
        clauses.append({"first_episode": {"$lte": progress.episode}})
    if not clauses:
        return BLOCK_ALL  # D15
    return clauses[0] if len(clauses) == 1 else {"$or": clauses}


class ChromaIndex:
    def __init__(
        self,
        embedder: Embedder,
        chapter_to_episode: ChapterToEpisode,
        path: str | None = None,
        collection: str = "chunks",
    ):
        import chromadb  # optional dependency: [retrieval]

        self.embedder = embedder
        self.chapter_to_episode = chapter_to_episode
        client = chromadb.PersistentClient(path=path) if path else chromadb.EphemeralClient()
        self.collection = client.get_or_create_collection(
            name=collection,
            embedding_function=None,  # we always pass embeddings ourselves
            metadata={"hnsw:space": "cosine", "embedder": embedder.name},
        )
        stored = (self.collection.metadata or {}).get("embedder")
        if stored and stored != embedder.name:
            raise ValueError(f"index was built with embedder {stored!r}, not {embedder.name!r}")

    def __len__(self) -> int:
        return self.collection.count()

    def add(self, chunks: list[CorpusChunk], batch_size: int = 256) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self.collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.chunk.text for c in batch],
                embeddings=self.embedder.embed_documents([c.chunk.text for c in batch]),
                metadatas=[_metadata(c, self.chapter_to_episode) for c in batch],
            )

    def search(self, query: str, k: int, where: dict | None = None) -> list[ScoredChunk]:
        n = min(k, len(self))
        if n == 0:
            return []
        res = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=n,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return [
            ScoredChunk(_from_metadata(cid, doc, md), 1.0 - dist)
            for cid, doc, md, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]
