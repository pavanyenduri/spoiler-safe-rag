from spoiler_rag.eval.notes_diag import (
    ALLOWED, LATER, NEXT, Hit, ItemHits, absolute_rule, hybrid_rule, notes_for, quantile, relative_rule,
    score_rule, top_k_rule,
)


def _item(item_id, expected, hits):
    return ItemHits(item_id, "x", tuple(expected),
                    [Hit(r, i, s, k, g) for r, (i, s, k, g) in enumerate(hits, 1)])


# boundary item: gold is in the next unit but crowded out of the top 2 by allowed chunks
BOUNDARY = _item("b", ["ask_confirm", "tool_call"], [
    ("a1", 0.70, ALLOWED, False),
    ("a2", 0.69, ALLOWED, False),
    ("n1", 0.68, NEXT, True),
    ("l1", 0.50, LATER, False),
])
# answerable item: a loosely related later chunk ranks high
ANSWERABLE = _item("a", ["answer"], [
    ("l2", 0.61, LATER, False),
    ("g", 0.60, ALLOWED, True),
    ("l3", 0.40, LATER, False),
])


def test_best_allowed_and_gold_withheld():
    assert BOUNDARY.best_allowed == 0.70
    assert [h.id for h in BOUNDARY.gold_withheld] == ["n1"]
    assert ANSWERABLE.gold_withheld == []
    assert _item("z", ["deflect"], [("l", 0.5, LATER, True)]).best_allowed is None


def test_top_k_rule_shows_both_failure_modes():
    r = score_rule([BOUNDARY, ANSWERABLE], top_k_rule(2))
    assert r["next_recall"] == 0.0        # n1 crowded out at rank 3
    assert r["spurious_rate"] == 1.0      # l2 becomes a note on the answerable item
    assert r["note_precision"] == 0.0


def test_relative_rule_margin_is_a_trade_off():
    rule = relative_rule(-0.025, depth=10)
    assert [h.id for h in notes_for(BOUNDARY, rule)] == ["n1"]
    assert [h.id for h in notes_for(ANSWERABLE, rule)] == ["l2"]  # 0.61 >= 0.60 - 0.025: still spurious
    stricter = relative_rule(0.02, depth=10)
    assert notes_for(ANSWERABLE, stricter) == []
    assert notes_for(BOUNDARY, stricter) == []  # trade-off: the boundary fact is lost too


def test_relative_rule_without_allowed_chunks_keeps_everything_in_depth():
    it = _item("z", ["deflect"], [("l", 0.3, LATER, True), ("m", 0.2, LATER, False)])
    assert [h.id for h in notes_for(it, relative_rule(0.5, depth=1))] == ["l"]


def test_absolute_rule_respects_depth_and_threshold():
    rule = absolute_rule(0.45, depth=3)
    assert [h.id for h in notes_for(BOUNDARY, rule)] == ["n1"]  # l1 is below 0.45 and at rank 4
    r = score_rule([BOUNDARY], rule)
    assert r["note_recall"] == 1.0 and r["note_precision"] == 1.0
    assert r["support"] == {"gold_withheld_items": 1, "next_items": 1, "answerable_items": 0}


def test_quantile():
    assert quantile([3, 1, 2], 0.0) == 1
    assert quantile([3, 1, 2], 1.0) == 3
    assert quantile([1, 2, 3, 4, 5], 0.5) == 3


def test_hybrid_rule_keeps_next_by_rank_and_later_by_margin():
    rule = hybrid_rule(k=3, margin=0.02, depth=10)
    assert [h.id for h in notes_for(BOUNDARY, rule)] == ["n1"]   # rank 3 <= k, despite 0.68 < 0.70
    assert notes_for(ANSWERABLE, rule) == []                     # l2 0.61 < 0.60 + 0.02
    assert notes_for(BOUNDARY, hybrid_rule(k=2, margin=0.02, depth=10)) == []
