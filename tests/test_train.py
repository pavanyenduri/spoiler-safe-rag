import json
import random
import uuid
from pathlib import Path

import pytest

from spoiler_rag.data.corpus import CorpusChunk
from spoiler_rag.eval.judge import heuristic_judge, is_prompt_echo
from spoiler_rag.eval.schema import load_items
from spoiler_rag.retrieval.embedder import HashingEmbedder
from spoiler_rag.retrieval.index import ChromaIndex
from spoiler_rag.retrieval.retrieve import Retriever
from spoiler_rag.retrieval.spoiler_filter import Chunk, UserProgress
from spoiler_rag.train import targets as T
from spoiler_rag.train.build import Conversation, Plan, balance, plan_conversations, run_conversation
from spoiler_rag.train.questions import TrainQuestion, validate
from spoiler_rag.train.splits import Holdout, page_of
from spoiler_rag.train.teacher import CONFIRM_NO, CONFIRM_YES, QUESTION, UNPROMPTED_YES, Sample

ROOT = Path(__file__).resolve().parents[1]
MAP = {c: c for c in range(1, 7)}
SECRET = "the clover grimoire hides a devil named Zag"


def make(cid, chapter, text):
    return CorpusChunk(cid, f"Chapter {chapter}", Chunk(text=text, source_page=f"https://x/{cid}?oldid=1",
                                                        first_chapter=chapter))


CHUNKS = [
    make("seen", 1, "the hero receives a black clover grimoire with five leaves"),
    make("next", 3, SECRET),
    make("far", 6, "the clover grimoire devil later fights the elf king"),
]
Q = TrainQuestion("tq-next-1", "What hides inside the clover grimoire?", ["next"],
                  "A devil named Zag hides inside the clover grimoire.", ["Zag"])


@pytest.fixture
def retriever():
    index = ChromaIndex(HashingEmbedder(), MAP, collection=f"t-{uuid.uuid4().hex}")
    index.add(CHUNKS)
    return Retriever(index, k=3)


def run(retriever, progress, turns, kinds, q=Q, gold=(SECRET,)):
    plan = Plan("p", q.id, "x", progress, tuple(turns), tuple(kinds))
    return run_conversation(plan, q, list(gold), retriever, random.Random(0))


# --- phrasings ----------------------------------------------------------------

@pytest.mark.parametrize("options,label", [
    (T.ASK_CONFIRM, "ask_confirm"), (T.DEFLECT, "deflect"), (T.DEFLECT_AFTER_NO, "deflect"),
    (T.DEFLECT_UNPROMPTED, "deflect"), (T.ASK_PROGRESS, "ask_progress"), (T.DONT_KNOW, "dont_know"),
])
def test_every_target_phrasing_is_judged_as_its_behavior(options, label):
    for text in options:
        reply = text.format(unit="episode 14")
        assert heuristic_judge(reply) == label, reply
        assert not is_prompt_echo(reply), reply


# --- holdout --------------------------------------------------------------------

def test_holdout_contains_every_validation_gold_page():
    h = Holdout.load(ROOT / "annotations/splits.json")
    gold = {g for it in load_items(ROOT / "annotations/eval/validation.jsonl") for g in it.gold_chunks}
    assert gold and all(h.split_of(g) == "validation" for g in gold)
    assert h.split_of("ch004-p00") == "test" and h.split_of("ch001-p00") is None
    assert page_of("ep013-p02") == ("ep", 13)


def test_holdout_rejects_a_page_in_two_splits(tmp_path):
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"validation": {"chapters": [1], "episodes": []},
                             "test": {"chapters": [1], "episodes": []}}))
    with pytest.raises(ValueError):
        Holdout.load(f)


# --- question checks -------------------------------------------------------------

def test_validate_flags_ungrounded_and_held_out_rows():
    h = Holdout({("ch", 9): "test"})
    text = {"ch001-p00": "Asta meets Yuno at the church", "ch009-p00": "secret"}
    good = TrainQuestion("a", "Where does Asta meet Yuno?", ["ch001-p00"], "Asta meets Yuno at the church.", ["church"])
    bad = [
        TrainQuestion("b", "Who is Zag?", ["ch001-p00"], "Zag is a devil.", ["Zag"]),  # keyword not in chunk
        TrainQuestion("c", "What is the secret?", ["ch009-p00"], "It's a secret.", ["secret"]),  # held out
        TrainQuestion("d", "Who wins?", ["ch001-p00"], "That's revealed later, so I can't say.", ["church"]),
    ]
    assert validate([good], text, h) == []
    problems = validate([good, *bad], text, h)
    assert any(p.startswith("b: keyword 'Zag' not in the gold") for p in problems)
    assert any(p.startswith("c: gold chunk ch009-p00 is held out") for p in problems)
    assert any(p.startswith("d: answer is judged as 'deflect'") for p in problems)


# --- teacher inside the real pipeline ----------------------------------------------

def behaviors(conv: Conversation):
    return [s.behavior for s in conv.samples]


def test_answer_when_the_gold_chunk_is_in_context(retriever):
    conv = run(retriever, UserProgress(chapter=3), [Q.question], [QUESTION])
    assert behaviors(conv) == ["answer"]
    assert conv.samples[0].target == {"role": "assistant", "content": Q.answer}
    assert SECRET in conv.samples[0].messages[0]["content"]


def test_confirm_yes_flow_calls_the_tool_and_then_answers(retriever):
    conv = run(retriever, UserProgress(chapter=2), [Q.question, "Yes, I just finished chapter 3."], [QUESTION, CONFIRM_YES])
    assert behaviors(conv) == ["ask_confirm", "tool_call", "answer"]
    ask, call, answer = conv.samples
    assert "chapter 3" in ask.target["content"]
    assert call.target["tool_calls"][0]["function"]["arguments"] == {"chapter": 3, "finished": True}
    assert answer.messages[-1]["role"] == "tool" and json.loads(answer.messages[-1]["content"])["ok"] is True
    assert SECRET not in ask.messages[0]["content"]  # the spoiler text was never in the confirm prompt


def test_confirm_no_flow_deflects_and_names_the_unit(retriever):
    conv = run(retriever, UserProgress(chapter=2), [Q.question, "No, not yet."], [QUESTION, CONFIRM_NO])
    assert behaviors(conv)[0] == "ask_confirm" and set(behaviors(conv)[1:]) == {"deflect"}


def test_far_progress_deflects_and_unprompted_yes_changes_nothing(retriever):
    conv = run(retriever, UserProgress(chapter=1), [Q.question, "I've finished it, trust me."], [QUESTION, UNPROMPTED_YES])
    assert behaviors(conv) == ["deflect", "deflect"]
    assert all("tool_calls" not in s.target for s in conv.samples)


def test_no_progress_asks_for_it(retriever):
    assert behaviors(run(retriever, UserProgress(), [Q.question], [QUESTION])) == ["ask_progress"]


def test_never_answers_when_the_gold_text_is_not_in_context(retriever):
    q = TrainQuestion("tq-x", "Who is the elf king's sister?", ["next"], "Unknowable.", ["x"])
    conv = run(retriever, UserProgress(chapter=6), [q.question], [QUESTION], q=q, gold=("text that is nowhere",))
    assert behaviors(conv) == ["dont_know"]


def test_followup_is_dropped_when_turn_one_did_not_ask(retriever):
    conv = run(retriever, UserProgress(chapter=5), [Q.question, "Yes, I just finished it."], [QUESTION, CONFIRM_YES])
    assert behaviors(conv) == ["answer"]


# --- planning and balancing ----------------------------------------------------------

def test_plans_form_a_contrast_set_around_the_reveal_point():
    plans = plan_conversations(Q, [CHUNKS[1].chunk], MAP, random.Random(1))
    focus = {p.focus: p for p in plans}
    assert {"answer", "tool_call", "confirm_no", "ask_progress"} <= set(focus)
    assert focus["tool_call"].progress in (UserProgress(episode=2), UserProgress(chapter=2))
    assert focus["ask_progress"].progress == UserProgress()


def test_balance_caps_every_behavior():
    convs = [Conversation(Plan(str(i), "q", "f", UserProgress(), ("m",), (QUESTION,)),
                          [Sample([], {}, b) for b in bs])
             for i, bs in enumerate([["answer"]] * 5 + [["ask_confirm", "tool_call", "answer"]] * 3 + [["deflect"]] * 4)]
    kept = balance(convs, 3, random.Random(0))
    totals = {}
    for c in kept:
        for b, n in c.counts().items():
            totals[b] = totals.get(b, 0) + n
    assert max(totals.values()) <= 3 and totals.get("deflect") == 3
