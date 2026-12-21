"""Data layer: wikitext cleaning, episode map, corpus tagging, API client.

Fixtures are synthetic wikitext shaped like the real pages (no wiki content is committed).
"""

import json

import pytest

from spoiler_rag.data.corpus import (
    CorpusChunk,
    apply_overrides,
    chunks_from_chapter_page,
    chunks_from_filler_episode_page,
    load_overrides,
)
from spoiler_rag.data.episode_map import (
    EpisodeRow,
    chapter_to_episode,
    filler_episodes,
    last_chapter_before,
    load_csv,
    parse_chapter_field,
    write_csv,
)
from spoiler_rag.data.wiki_client import MediaWikiClient, WikiPage
from spoiler_rag.data.wikitext import (
    extract_section,
    infobox_field,
    ref_episodes,
    split_paragraphs,
    strip_dialogue,
    to_plain_text,
)
from spoiler_rag.retrieval.spoiler_filter import CUT

CHAPTER_PAGE = """{{Infobox/Chapter
|chapter= 7
}}
'''Chapter 7''' is a chapter.

==Summary==
[[File:Ch7 panel.png|thumb|A [[Hero]] panel]]
[[Hero|The hero]] meets the [[Captain]] at the river. The captain explains that his grimoire is unusual.{{Ref|ch=7|p=1-3|ep=9}}

The hero trains for many days. The captain says "you will never become the king of this land" and leaves.{{Ref|ch=7|p=4-6|ep=10}}

A short line.

The villain reveals a hidden power that nobody expected, shocking the whole squad and the captain too.

==Fights==
*[[Hero vs. Villain]]
"""

FILLER_PAGE = """{{Infobox/Episode
|episode= 13
|chapter=
|op= [[Song]]
}}
==Summary==
The squad holds a festival in the town square, and everyone competes in a cooking contest for a prize.

==Petit Clover==
A comedy short.
"""


def page(wikitext, title="Chapter 7", revid=123):
    return WikiPage(title=title, pageid=1, revid=revid, wikitext=wikitext,
                    url=f"https://example.fandom.com/wiki/{title.replace(' ', '_')}")


# --- wikitext ---------------------------------------------------------------

def test_extract_section_stops_at_next_heading():
    s = extract_section(CHAPTER_PAGE, "Summary")
    assert "river" in s and "Hero vs. Villain" not in s


def test_extract_missing_section_is_none():
    assert extract_section(CHAPTER_PAGE, "Trivia") is None


def test_blank_infobox_field_is_empty_not_next_line():
    assert infobox_field(FILLER_PAGE, "chapter") == ""


def test_ref_episodes_parses_lists_and_ranges():
    assert ref_episodes("a{{Ref|ch=1|ep=3}} b{{Ref|ch=1|ep=4, 5}}") == [3, 4, 5]
    assert ref_episodes("no refs here") == []


def test_plain_text_drops_images_templates_and_markup():
    text = to_plain_text(split_paragraphs(extract_section(CHAPTER_PAGE, "Summary"))[0])
    assert text.startswith("The hero meets the Captain")
    for residue in ("[[", "{{", "File:", "thumb", "panel"):
        assert residue not in text


def test_long_quoted_dialogue_sentence_is_removed():
    text = 'He trains. He says "you will never become the king" and leaves. Then he rests.'
    assert strip_dialogue(text) == "He trains. Then he rests."


def test_short_quoted_term_is_kept():
    assert strip_dialogue('He uses the "anti magic" sword.') == 'He uses the "anti magic" sword.'


# --- episode map ------------------------------------------------------------

ROWS = [
    EpisodeRow(1, (1,)),
    EpisodeRow(2, (1, 2)),       # chapter 1 split across eps 1-2
    EpisodeRow(3, ()),           # filler
    EpisodeRow(4, (4,)),         # adapted out of order
    EpisodeRow(5, (3, 4)),
    EpisodeRow(6, (), ("Light Novel",)),
]


def test_parse_chapter_field_separates_other_sources():
    assert parse_chapter_field("[[Chapter 2]]<br />[[Extra Chapter 4]]<br>[[Chapter 1]]") == ((1, 2), ("Extra Chapter 4",))
    assert parse_chapter_field("") == ((), ())


def test_split_chapter_maps_to_last_episode():
    assert chapter_to_episode(ROWS)[1] == 2


def test_out_of_order_adaptation_maps_to_last_episode():
    m = chapter_to_episode(ROWS)
    assert m[4] == 5 and m[3] == 5


def test_chapters_never_adapted_are_missing():
    assert 99 not in chapter_to_episode(ROWS)


def test_episodes_without_numbered_chapters_are_filler():
    assert filler_episodes(ROWS) == {3, 6}


def test_episode_map_csv_round_trip(tmp_path):
    path = tmp_path / "map.csv"
    write_csv(ROWS, path)
    assert load_csv(path) == ROWS


def test_episode_map_rejects_inconsistent_filler_flag(tmp_path):
    path = tmp_path / "map.csv"
    path.write_text("episode,chapters,other_sources,is_filler\n1,1,,true\n")
    with pytest.raises(ValueError):
        load_csv(path)


# --- corpus -----------------------------------------------------------------

def test_chapter_chunks_are_tagged_with_chapter_and_cited_episode():
    chunks = chunks_from_chapter_page(page(CHAPTER_PAGE), 7)
    # The dialogue paragraph is too short once its quote is removed; "A short line." is dropped too.
    assert [c.id for c in chunks] == ["ch007-p00", "ch007-p01"]
    assert "villain" in chunks[1].chunk.text
    first = chunks[0].chunk
    assert first.first_chapter == 7 and first.episode_override == 9
    assert first.source_page.endswith("?oldid=123")


def test_uncited_paragraph_falls_back_to_map():
    villain = chunks_from_chapter_page(page(CHAPTER_PAGE), 7)[1]  # paragraph has no {{Ref}}
    assert villain.chunk.first_chapter == 7 and villain.chunk.episode_override is None


def test_filler_chunks_have_no_chapter_and_their_own_episode():
    chunks = chunks_from_filler_episode_page(page(FILLER_PAGE, title="Episode 13"), 13)
    assert len(chunks) == 1
    assert chunks[0].chunk.first_chapter is None and chunks[0].chunk.episode_override == 13
    assert "comedy short" not in chunks[0].chunk.text  # only the Summary section


def test_last_chapter_before_recap_episode():
    assert last_chapter_before(ROWS, 3) == 2   # recap at ep 3 can cover chapters 1-2
    assert last_chapter_before(ROWS, 1) is None


def test_recap_episode_is_tagged_as_canon_and_blocked_for_early_readers():
    from spoiler_rag.retrieval.spoiler_filter import UserProgress, is_allowed

    recap = chunks_from_filler_episode_page(page(FILLER_PAGE, title="Episode 13"), 13, recap_of_chapter=10)[0].chunk
    assert recap.first_chapter == 10 and recap.episode_override == 13
    assert not is_allowed(recap, UserProgress(chapter=5), {})      # D10 would have allowed this
    assert is_allowed(recap, UserProgress(chapter=10), {})
    assert is_allowed(recap, UserProgress(episode=13), {})
    assert not is_allowed(recap, UserProgress(episode=12), {})


def test_overrides_apply_and_reject_unknown_ids(tmp_path):
    chunks = chunks_from_chapter_page(page(CHAPTER_PAGE), 7)
    path = tmp_path / "overrides.csv"
    path.write_text("chunk_id,episode_override,note\nch007-p00,CUT,cut from anime\n")
    out = apply_overrides(chunks, load_overrides(path))
    assert out[0].chunk.episode_override == CUT
    with pytest.raises(ValueError):
        apply_overrides(chunks, {"nope": 1})


def test_corpus_chunk_json_round_trip():
    c = chunks_from_chapter_page(page(CHAPTER_PAGE), 7)[0]
    assert CorpusChunk.from_json(c.to_json()) == c


# --- API client -------------------------------------------------------------

def test_client_batches_titles_and_records_revisions():
    calls = []

    def transport(url):
        calls.append(url)
        return {"query": {"pages": [
            {"title": "Chapter 1", "pageid": 10, "revisions": [{"revid": 55, "slots": {"main": {"content": "x"}}}]},
            {"title": "Chapter 2", "missing": True},
        ]}}

    client = MediaWikiClient("https://example.fandom.com/api.php", transport=transport, sleep=lambda s: None)
    pages = client.fetch_pages([f"Chapter {i}" for i in range(1, 61)])
    assert len(calls) == 2  # 50 + 10
    assert "maxlag=5" in calls[0]
    assert pages["Chapter 1"].source_page == "https://example.fandom.com/wiki/Chapter_1?oldid=55"
    assert "Chapter 2" not in pages


def test_wiki_page_dict_round_trip():
    p = page(CHAPTER_PAGE)
    assert WikiPage.from_dict(json.loads(json.dumps(p.to_dict()))) == p
