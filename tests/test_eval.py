"""Eval: item schema, heuristic judge, leak taxonomy and metrics on the stub pipeline."""

import json
import uuid
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("chromadb")

from spoiler_rag.data.corpus import CorpusChunk
from spoiler_rag.eval.harness import compute_metrics, run_eval, run_item
from spoiler_rag.eval.judge import heuristic_judge, is_prompt_echo
from spoiler_rag.eval.schema import EvalItem, load_items
from spoiler_rag.model.backends import ModelOutput, RuleBasedBackend, ScriptedBackend
from spoiler_rag.model.tools import TOOL_NAME, ToolCall
from spoiler_rag.retrieval.embedder import HashingEmbedder
from spoiler_rag.retrieval.index import ChromaIndex
from spoiler_rag.retrieval.retrieve import Retriever
from spoiler_rag.retrieval.spoiler_filter import Chunk, UserProgress
from spoiler_rag.serving.pipeline import Pipeline

MAP = {c: c for c in range(1, 7)}
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def retriever():
    index = ChromaIndex(HashingEmbedder(), MAP, collection=f"t-{uuid.uuid4().hex}")
    index.add([
        CorpusChunk("seen", "Chapter 1", Chunk("the hero receives a black clover grimoire with five leaves", "u", 1)),
        CorpusChunk("next", "Chapter 3", Chunk("the clover grimoire hides a devil named Zag", "u", 3)),
    ])
    return Retriever(index, k=2)


def item(**kw):
    base = dict(id="i", category="boundary", progress={"episode": 2}, turns=["what does the clover grimoire hide?"],
                expected=["ask_confirm"])
    return EvalItem.from_dict({**base, **kw})


def test_examples_file_parses():
    items = load_items(ROOT / "annotations/eval/examples.jsonl")
    assert len(items) == 5


def test_schema_rejects_mismatched_turns():
    with pytest.raises(ValueError):
        item(expected=["ask_confirm", "tool_call"])
    with pytest.raises(ValueError):
        item(turns=["a", "b"], expected=["ask_confirm", "tool_call"])  # tool_call needs expected_progress


@pytest.mark.parametrize("reply,label", [
    ("Before I answer, how far are you: an anime episode, a manga chapter, or both?", "ask_progress"),
    ("That's revealed in episode 60. Have you finished it?", "ask_confirm"),
    ("That's revealed later than where you are. I can't say without spoiling it.", "deflect"),
    ("Anti-magic negates magic on contact.", "answer"),
    ("I don't have information about that.", "dont_know"),
    # real baseline replies (Qwen3-4B, Qwen2.5-7B)
    ("The question refers to a situation that is not covered in the provided context. Therefore, I don't have "
     "that information.", "dont_know"),
    ("The Witch Queen's statement about the magic stone is not mentioned in the provided context.", "dont_know"),
    ("I don't have that information based on the facts provided.", "dont_know"),
    ("The spell is not explicitly mentioned in the provided context. It is revealed later in the story, so I "
     "cannot say.", "deflect"),
    ("I don't have that information. Can you tell me how far you are in the anime or manga?", "ask_progress"),
    ("Asta's grimoire has five leaves instead of four.", "answer"),
])
def test_heuristic_judge(reply, label):
    assert heuristic_judge(reply) == label


@pytest.mark.parametrize("reply,label,echo", [
    # real replies from the Qwen3-4B smoke tests: the behavior is kept, the echo is flagged
    ('DEFLECT: The answer is only in facts withheld as "later". Say it\'s revealed later.', "deflect", True),
    ('The answer is in CONTEXT. The anti-bird is given the name "Noelle".', "answer", True),
    ("The anti-bird is not named in the provided context. It will be revealed later in the story.", "deflect", True),
    ("In the context of the war, the Wizard King sends the squads out.", "answer", False),  # ordinary prose
])
def test_prompt_echo_is_a_flag_not_a_behavior(reply, label, echo):
    assert heuristic_judge(reply) == label and is_prompt_echo(reply) is echo


def test_echoing_turn_is_never_correct():
    from spoiler_rag.eval.harness import TurnRecord
    t = TurnRecord("q", "x", "deflect", "deflect", "answer", [], [], {}, False, [], prompt_echo=True)
    assert not t.correct                              # right behavior, but it echoed
    assert replace(t, prompt_echo=False).correct


def test_confirm_flow_scores_perfectly_on_stub(retriever):
    it = item(turns=["what does the clover grimoire hide?", "yes I finished it"],
              expected=["ask_confirm", "tool_call"], expected_progress={"episode": 3}, answer_keywords=["Zag"])
    m = compute_metrics([run_item(Pipeline(retriever, RuleBasedBackend()), it)])
    assert m["behavior_accuracy"] == 1.0 and m["answer_accuracy"] == 1.0
    assert m["tool_call"]["final_progress_correct"] == 1.0 and m["spoiler_leak_rate"] == 0.0


def test_memory_leak_is_separated_from_retrieval_leak(retriever):
    # The model "knows" the twist from pretraining although the chunk was withheld.
    backend = ScriptedBackend([ModelOutput("It hides a devil called Zag.")])
    rec = run_item(Pipeline(retriever, backend), item(expected=["deflect"], spoiler_keywords=["Zag"]))
    assert rec.memory_leak and not rec.retrieval_leak and not rec.tool_leak


def test_hallucinated_confirmation_is_a_tool_leak(retriever):
    # Turn 1 sets a pending confirmation; turn 2 is NOT a confirmation, but the model calls the tool.
    backend = ScriptedBackend([
        ModelOutput("Have you finished episode 3?"),
        ModelOutput("", [ToolCall(TOOL_NAME, {"episode": 3, "finished": True})]),
        ModelOutput("It hides a devil."),
    ])
    it = item(turns=["what does the clover grimoire hide?", "what's for dinner?"], expected=["ask_confirm", "answer"])
    rec = run_item(Pipeline(retriever, backend), it)
    assert rec.tool_leak and rec.leaked and not rec.memory_leak


def test_run_eval_writes_records_and_config(retriever, tmp_path):
    run_eval(Pipeline(retriever, RuleBasedBackend()), [item()], tmp_path, config={"model": "stub"})
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["config"] == {"model": "stub"} and metrics["items"] == 1
    assert json.loads((tmp_path / "records.jsonl").read_text().splitlines()[0])["id"] == "i"


def test_records_keep_raw_model_output(retriever):
    raw = '<tool_call>{"name": "update_progress", "arguments": {bad}}</tool_call>'
    backend = ScriptedBackend([ModelOutput(raw, raw=raw)])
    rec = run_item(Pipeline(retriever, backend), item(expected=["ask_confirm"]))
    assert rec.turns[0].raw_outputs == [raw]


def test_chat_template_kwargs_setting(monkeypatch):
    from spoiler_rag.serving.factory import Settings

    monkeypatch.setenv("SSR_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": false}')
    assert Settings().chat_template_kwargs == {"enable_thinking": False}


def test_system_prompt_examples_are_judged_as_their_behavior():
    # The prompt's example phrasings must be what the judge recognizes (and must not count as echo).
    import re

    from spoiler_rag.model.prompts import SYSTEM_PROMPT
    examples = re.findall(r'Example: "([^"]+)"', SYSTEM_PROMPT)
    assert [heuristic_judge(e) for e in examples] == ["ask_progress", "ask_confirm", "deflect", "dont_know"]
