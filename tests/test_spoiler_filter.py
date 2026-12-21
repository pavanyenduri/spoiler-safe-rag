"""Tests encode the spoiler-rule decisions from the design discussion.

Toy timeline: chapter 1 -> ep 1, chapter 2 is split across eps 1-2 (maps to the
LAST one, ep 2), chapter 3 -> ep 3. The anime ends at chapter 3; chapter 4+ is manga-only.
"""

from spoiler_rag.retrieval.spoiler_filter import CUT, Chunk, UserProgress, is_allowed

MAP = {1: 1, 2: 2, 3: 3}


def canon(chapter, override=None):
    return Chunk(text="...", source_page="wiki#rev", first_chapter=chapter, episode_override=override)


def filler(episode):
    return Chunk(text="...", source_page="wiki#rev", first_chapter=None, episode_override=episode)


# --- Anime-only watchers ---------------------------------------------------

def test_canon_fact_before_episode_cutoff_is_allowed():
    assert is_allowed(canon(1), UserProgress(episode=1), MAP)


def test_canon_fact_after_episode_cutoff_is_blocked():
    assert not is_allowed(canon(3), UserProgress(episode=2), MAP)


def test_split_chapter_defaults_to_last_episode_and_over_blocks():
    assert not is_allowed(canon(2), UserProgress(episode=1), MAP)


def test_episode_override_gives_exact_episode():
    assert is_allowed(canon(2, override=1), UserProgress(episode=1), MAP)


def test_manga_only_fact_is_spoiler_for_anime_only_watcher():  # decision #1
    assert not is_allowed(canon(4), UserProgress(episode=3), MAP)


def test_filler_ahead_of_anime_watcher_is_blocked():
    assert not is_allowed(filler(3), UserProgress(episode=2), MAP)


# --- Manga readers -----------------------------------------------------------

def test_manga_reader_sees_facts_up_to_their_chapter():
    assert is_allowed(canon(4), UserProgress(chapter=4), MAP)
    assert not is_allowed(canon(5), UserProgress(chapter=4), MAP)


def test_filler_is_allowed_for_manga_reader():  # decision #2
    assert is_allowed(filler(2), UserProgress(chapter=1), MAP)


# --- Mixed users (the "chapter 80" case) ------------------------------------

def test_cut_content_allowed_if_user_read_that_chapter():
    assert is_allowed(canon(2, override=CUT), UserProgress(episode=3, chapter=2), MAP)


def test_cut_content_blocked_for_anime_only_watcher():
    assert not is_allowed(canon(2, override=CUT), UserProgress(episode=3), MAP)


def test_filler_ahead_of_mixed_user_anime_progress_is_blocked():
    assert not is_allowed(filler(3), UserProgress(episode=1, chapter=1), MAP)


def test_filler_already_watched_by_mixed_user_is_allowed():
    assert is_allowed(filler(1), UserProgress(episode=1, chapter=1), MAP)


# --- No progress -------------------------------------------------------------

def test_user_with_no_progress_is_allowed_nothing():
    assert not is_allowed(canon(1), UserProgress(), MAP)
    assert not is_allowed(filler(1), UserProgress(), MAP)
