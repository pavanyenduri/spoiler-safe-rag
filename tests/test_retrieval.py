"""Retrieval: pre-filter soundness, filtered retrieval, withheld notes, boundary facts.

Toy timeline: chapter c is adapted by episode c (c = 1..6). Chapter 7 is never animated.
"""

import itertools
import uuid

import pytest

pytest.importorskip("chromadb")

from spoiler_rag.data.corpus import CorpusChunk
from spoiler_rag.retrieval.boundary import boundary_progress
from spoiler_rag.retrieval.embedder import HashingEmbedder
from spoiler_rag.retrieval.index import BLOCK_ALL, ChromaIndex, prefilter_where
from spoiler_rag.retrieval.retrieve import Retriever
from spoiler_rag.retrieval.spoiler_filter import CUT, Chunk, UserProgress, is_allowed

MAP = {c: c for c in range(1, 7)}


def make(cid, chapter, override=None, text=None):
    return CorpusChunk(cid, f"Chapter {chapter}" if chapter else "Episode", Chunk(
        text=text or f"fact {cid} about the hero and the grimoire",
        source_page=f"https://example/wiki/{cid}?oldid=1",
        first_chapter=chapter,
        episode_override=override,
    ))


# Every tagging shape: canon via map, canon with exact episode, CUT, never animated, filler.
GRID = (
    [make(f"c{c}", c) for c in range(1, 8)]
    + [make(f"c{c}-o{o}", c, o) for c in range(1, 7) for o in range(1, 7)]
    + [make(f"c{c}-cut", c, CUT) for c in range(1, 7)]
    + [make(f"f{e}", None, e) for e in range(1, 7)]
)
PROGRESS = [
    UserProgress(episode=e, chapter=c)
    for e, c in itertools.product([None, 0, 1, 3, 6, 9], [None, 0, 1, 3, 7, 9])
]


@pytest.fixture(scope="module")
def grid_index():
    index = ChromaIndex(HashingEmbedder(), MAP, collection=f"t-{uuid.uuid4().hex}")
    index.add(GRID)
    return index


def allowed_ids(progress):
    return {c.id for c in GRID if is_allowed(c.chunk, progress, MAP)}


def prefiltered_ids(index, progress):
    where = prefilter_where(progress)
    if where == BLOCK_ALL:
        return set()
    return set(index.collection.get(where=where)["ids"])


@pytest.mark.parametrize("progress", PROGRESS, ids=str)
def test_prefilter_never_excludes_an_allowed_chunk(grid_index, progress):
    assert allowed_ids(progress) <= prefiltered_ids(grid_index, progress)


@pytest.mark.parametrize("progress", PROGRESS, ids=str)
def test_prefilter_matches_is_allowed_exactly(grid_index, progress):
    # Not required for safety (is_allowed re-checks), but a mismatch means wasted recall.
    assert prefiltered_ids(grid_index, progress) == allowed_ids(progress)


@pytest.mark.parametrize("prefilter", [True, False])
@pytest.mark.parametrize("progress", PROGRESS, ids=str)
def test_retrieve_never_returns_a_disallowed_chunk(grid_index, progress, prefilter):
    result = Retriever(grid_index, k=8, prefilter=prefilter).retrieve("hero grimoire fact", progress)
    for c in result.allowed:
        assert is_allowed(c.item.chunk, progress, MAP)


def test_round_trip_through_index_preserves_tags(grid_index):
    got = {c.item.id: c.item for c in grid_index.search("fact", k=len(GRID))}
    assert got == {c.id: c for c in GRID}


def test_no_progress_returns_nothing(grid_index):
    result = Retriever(grid_index).retrieve("hero", UserProgress())
    assert not result.allowed and not result.withheld and not result.progress_known


# --- withheld notes and boundary facts --------------------------------------

@pytest.fixture
def small_index():
    index = ChromaIndex(HashingEmbedder(), MAP, collection=f"t-{uuid.uuid4().hex}")
    index.add([
        make("seen", 1, text="the hero obtains a black grimoire with a five leaf clover"),
        make("next", 3, text="the hero black grimoire five leaf clover hides a devil"),
        make("far", 6, text="the hero black grimoire five leaf clover devil has a true name"),
        make("other", 2, text="a cooking festival happens in the castle town"),
    ])
    return index


def test_withheld_notes_mark_boundary_and_far_facts(small_index):
    result = Retriever(small_index, k=3).retrieve("hero black grimoire five leaf clover", UserProgress(episode=2))
    assert [c.item.id for c in result.allowed][:1] == ["seen"]
    assert sorted(n.is_boundary for n in result.withheld) == [False, True]
    assert result.boundary_unlocks == [UserProgress(episode=3)]


def test_withheld_notes_carry_no_text(small_index):
    result = Retriever(small_index, k=3).retrieve("devil true name", UserProgress(episode=1))
    for note in result.withheld:
        assert set(vars(note)) == {"unlock"}


def test_boundary_episode_and_chapter():
    nxt = make("x", 4).chunk
    assert boundary_progress(nxt, UserProgress(episode=3), MAP) == UserProgress(episode=4)
    assert boundary_progress(nxt, UserProgress(chapter=3), MAP) == UserProgress(chapter=4)
    assert boundary_progress(nxt, UserProgress(episode=2), MAP) is None  # two ahead: deflect
    assert boundary_progress(nxt, UserProgress(episode=4), MAP) is None  # already allowed


def test_boundary_needs_known_progress():
    assert boundary_progress(make("x", 1).chunk, UserProgress(), MAP) is None


def test_cut_content_is_not_an_episode_boundary_but_is_a_chapter_one():
    cut = make("x", 4, CUT).chunk
    assert boundary_progress(cut, UserProgress(episode=3), MAP) is None
    assert boundary_progress(cut, UserProgress(episode=9, chapter=3), MAP) == UserProgress(episode=9, chapter=4)


def test_filler_boundary_for_anime_watchers():
    f = make("f", None, 5).chunk
    assert boundary_progress(f, UserProgress(episode=4, chapter=1), MAP) == UserProgress(episode=5, chapter=1)
