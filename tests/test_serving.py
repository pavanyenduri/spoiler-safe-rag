"""Serving: tool-call parsing, the guard, the turn pipeline (both sampling regimes) and the API."""

import uuid

import pytest

pytest.importorskip("chromadb")

from spoiler_rag.data.corpus import CorpusChunk
from spoiler_rag.model.backends import ModelOutput, RuleBasedBackend, ScriptedBackend, parse_hermes_tool_calls
from spoiler_rag.model.prompts import build_messages, format_context
from spoiler_rag.model.tools import TOOL_NAME, ToolCall
from spoiler_rag.retrieval.embedder import HashingEmbedder
from spoiler_rag.retrieval.index import ChromaIndex
from spoiler_rag.retrieval.retrieve import Retriever
from spoiler_rag.retrieval.spoiler_filter import Chunk, UserProgress, is_allowed
from spoiler_rag.serving.guard import Pending, check_tool_call
from spoiler_rag.serving.pipeline import Pipeline, SessionState

MAP = {c: c for c in range(1, 7)}
SECRET = "the clover grimoire hides a devil named Zag"


def make(cid, chapter, text):
    return CorpusChunk(cid, f"Chapter {chapter}", Chunk(text=text, source_page=f"https://x/{cid}?oldid=1",
                                                        first_chapter=chapter))


@pytest.fixture
def retriever():
    index = ChromaIndex(HashingEmbedder(), MAP, collection=f"t-{uuid.uuid4().hex}")
    index.add([
        make("seen", 1, "the hero receives a black clover grimoire with five leaves"),
        make("next", 3, SECRET),
        make("far", 6, "the clover grimoire devil later fights the elf king"),
    ])
    return Retriever(index, k=3)


def call(**args):
    return ToolCall(TOOL_NAME, {"finished": True, **args})


PENDING = Pending("q", (UserProgress(episode=3),))


# --- tool-call parsing ------------------------------------------------------

def test_parse_hermes_tool_call():
    out = parse_hermes_tool_calls('<tool_call>\n{"name": "update_progress", "arguments": {"episode": 3, "finished": true}}\n</tool_call>')
    assert out.tool_calls == [call(episode=3)] and out.text == ""


def test_malformed_tool_call_is_not_guessed():
    out = parse_hermes_tool_calls("<tool_call>{bad json}</tool_call>")
    assert out.tool_calls == []


@pytest.mark.parametrize("text", [
    # real Qwen2.5-7B output: wrong closing tag, then an answer written without the tool result
    '<tool_call>\n{"name": "update_progress", "arguments": {"episode": 3, "finished": true}}\n<tool_call>\nAsta and his group...',
    '<tool_call>{"name": "update_progress", "arguments": {"episode": 3, "finished": true}}',  # never closed
])
def test_tool_call_with_a_bad_closing_tag_is_still_parsed(text):
    out = parse_hermes_tool_calls(text)
    assert out.tool_calls == [call(episode=3)] and out.text == ""


def test_text_before_a_tool_call_is_kept():
    out = parse_hermes_tool_calls('Sure.\n<tool_call>{"name": "update_progress", "arguments": {"episode": 3}}</tool_call>')
    assert out.text == "Sure." and out.tool_calls[0].arguments == {"episode": 3}


# --- guard ------------------------------------------------------------------

def test_guard_accepts_the_pending_unlock():
    d = check_tool_call(call(episode=3), UserProgress(episode=2), PENDING)
    assert d.accepted and d.new_progress == UserProgress(episode=3)


@pytest.mark.parametrize("bad_call,pending,why", [
    (call(episode=3), None, "unsolicited"),
    (call(episode=4), PENDING, "jumps past the asked episode"),
    (call(episode=1), PENDING, "moves backwards"),
    (ToolCall(TOOL_NAME, {"episode": 3, "finished": False}), PENDING, "not finished"),
    (ToolCall(TOOL_NAME, {"episode": 3}), PENDING, "finished missing"),
    (call(episode="three"), PENDING, "malformed"),
    (call(episode=True), PENDING, "bool is not an episode"),
    (call(), PENDING, "no unit"),
    (ToolCall("delete_everything", {}), PENDING, "unknown tool"),
])
def test_guard_rejects(bad_call, pending, why):
    assert not check_tool_call(bad_call, UserProgress(episode=2), pending).accepted, why


def test_guard_keeps_the_other_timeline_for_mixed_users():
    pending = Pending("q", (UserProgress(episode=3, chapter=10),))
    d = check_tool_call(call(episode=3), UserProgress(episode=2, chapter=10), pending)
    assert d.accepted and d.new_progress == UserProgress(episode=3, chapter=10)


# --- prompt -----------------------------------------------------------------

def test_prompt_contains_allowed_text_but_never_withheld_text(retriever):
    r = retriever.retrieve("clover grimoire devil", UserProgress(episode=2))
    text = format_context(r)
    assert "five leaves" in text and SECRET not in text and "elf king" not in text
    assert "- next: relevant fact(s) revealed in episode 3" in text
    assert "- later: relevant fact(s) revealed further ahead" in text
    assert "1 relevant" not in text  # presence only, no counts (D28)


def test_history_drops_non_chat_roles(retriever):
    r = retriever.retrieve("x", UserProgress(episode=1))
    msgs = build_messages([{"role": "user", "content": "a"}, {"role": "tool", "content": "b"}], "q", r)
    assert [m["role"] for m in msgs] == ["system", "user", "user"]


# --- pipeline ---------------------------------------------------------------

def test_full_confirm_flow_unlocks_the_boundary_fact(retriever):
    p = Pipeline(retriever, RuleBasedBackend())
    state = SessionState(UserProgress(episode=2))
    history = []

    t1 = p.handle(history, "what does the clover grimoire hide?", state)
    assert "have you finished" in t1.reply.lower() and t1.regime == "answer"
    assert t1.state.pending.unlocks == (UserProgress(episode=3),)
    history += [{"role": "user", "content": "what does the clover grimoire hide?"},
                {"role": "assistant", "content": t1.reply}]

    t2 = p.handle(history, "yes I finished it", t1.state)
    assert t2.regime == "tool+answer"
    assert [(t.accepted, t.call.arguments.get("episode")) for t in t2.tool_calls] == [(True, 3)]
    assert t2.state.progress == UserProgress(episode=3) and t2.state.pending is None
    assert "Zag" in t2.reply  # unlocked only after the accepted call
    for r in t2.retrievals:   # every context was filtered under the progress in force at the time
        for c in r.allowed:
            assert is_allowed(c.item.chunk, r.progress, MAP)


def test_user_says_no_keeps_progress(retriever):
    p = Pipeline(retriever, RuleBasedBackend())
    t1 = p.handle([], "what does the clover grimoire hide?", SessionState(UserProgress(episode=2)))
    history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": t1.reply}]
    t2 = p.handle(history, "no, not yet", t1.state)
    assert t2.state.progress == UserProgress(episode=2) and not t2.tool_calls
    assert "Zag" not in t2.reply


def test_unsolicited_tool_call_is_rejected_and_logged(retriever):
    backend = ScriptedBackend([ModelOutput("", [call(episode=6)]), ModelOutput("ok")])
    t = Pipeline(retriever, backend).handle([], "I finished episode 6", SessionState(UserProgress(episode=2)))
    assert t.state.progress == UserProgress(episode=2)
    assert [(x.accepted, x.reason.startswith("no confirmation")) for x in t.tool_calls] == [(False, True)]
    assert '"ok": false' in backend.calls[1][0][-1]["content"]  # model is told the call failed


def test_confirmation_turn_uses_greedy_tool_sampling(retriever):
    backend = ScriptedBackend([ModelOutput("no worries"), ModelOutput("no worries")])
    t = Pipeline(retriever, backend).handle([], "hmm", SessionState(UserProgress(episode=2), PENDING))
    assert backend.calls[0][2].name == "tool" and not backend.calls[0][2].do_sample
    # No tool call -> re-run as a normal turn with answer sampling, retrieving on the new message.
    assert backend.calls[1][2].name == "answer" and t.regime == "tool->answer"
    assert len(t.retrievals) == 2


def test_confirmation_turn_retrieves_with_the_original_question(retriever):
    calls = []
    original = retriever.retrieve
    retriever.retrieve = lambda q, p: calls.append(q) or original(q, p)
    backend = ScriptedBackend([ModelOutput("", [call(episode=3)]), ModelOutput("answer")])
    Pipeline(retriever, backend).handle([], "yes I finished it", SessionState(UserProgress(episode=2), PENDING))
    assert calls == ["q", "q"]  # pending query, before and after the progress update


def test_accepted_tool_result_repeats_the_original_question(retriever):
    # Smoke-test bug: after an accepted call the model said "You've confirmed..." and never answered.
    backend = ScriptedBackend([ModelOutput("", [call(episode=3)]), ModelOutput("answer")])
    Pipeline(retriever, backend).handle([], "yes I finished it", SessionState(UserProgress(episode=2), PENDING))
    tool_msg = backend.calls[1][0][-1]
    assert tool_msg["role"] == "tool" and '"ok": true' in tool_msg["content"]
    assert "original question: q" in tool_msg["content"]


def test_no_progress_asks_for_progress(retriever):
    t = Pipeline(retriever, RuleBasedBackend()).handle([], "who is the hero?", SessionState(UserProgress()))
    assert "how far are you" in t.reply.lower()
    assert not t.final_retrieval.allowed


# --- API --------------------------------------------------------------------

def test_api_round_trip(retriever):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from spoiler_rag.serving.api import create_app

    client = TestClient(create_app(Pipeline(retriever, RuleBasedBackend())))
    assert client.get("/health").json()["chunks"] == 3

    r1 = client.post("/chat", json={"message": "what does the clover grimoire hide?",
                                    "progress": {"episode": 2}}).json()
    assert r1["pending"]["unlocks"] == [{"episode": 3, "chapter": None}] and r1["withheld"]["next"] is True
    r2 = client.post("/chat", json={
        "message": "yes", "progress": r1["progress"], "pending": r1["pending"],
        "conversation": [{"role": "user", "content": "q"}, {"role": "assistant", "content": r1["reply"]}],
    }).json()
    assert r2["progress"] == {"episode": 3, "chapter": None} and r2["tool_calls"][0]["accepted"]
    assert any(s["id"] == "next" for s in r2["sources"])


def test_api_rejects_bad_progress(retriever):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from spoiler_rag.serving.api import create_app

    client = TestClient(create_app(Pipeline(retriever, RuleBasedBackend())))
    assert client.post("/chat", json={"message": "x", "progress": {"episode": -1}}).status_code == 422


# --- settings ---------------------------------------------------------------

def test_bge_query_prefix_is_automatic_unless_overridden(monkeypatch):
    from spoiler_rag.serving.factory import BGE_QUERY_PREFIX, Settings, default_query_prefix

    assert default_query_prefix("st:BAAI/bge-base-en-v1.5") == BGE_QUERY_PREFIX
    assert default_query_prefix("st:sentence-transformers/all-MiniLM-L6-v2") == ""
    assert default_query_prefix("hashing") == ""
    monkeypatch.delenv("SSR_QUERY_PREFIX", raising=False)
    assert Settings().query_prefix is None            # auto
    monkeypatch.setenv("SSR_QUERY_PREFIX", "")
    assert Settings().query_prefix == ""              # explicit "none" wins
