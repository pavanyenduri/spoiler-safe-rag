"""One conversational turn: retrieve -> filter -> generate -> (tool call -> guard -> re-retrieve -> generate).

Normal turn (no confirmation pending):
    retrieve(message) under current progress, ANSWER sampling. If the context had "next"
    withheld facts, a confirmation becomes pending for the following turn.
Confirmation turn (pending set):
    retrieve(original question) under current progress, so the model sees the same "next"
    note it asked about, with TOOL sampling (greedy). (Appending the user's "yes, I finished it"
    to the query shifts retrieval and can push the boundary fact out of the top-k.)
    If the model calls update_progress and the guard accepts it, progress advances, retrieval
    re-runs with the new progress and the model answers with ANSWER sampling. A rejected call
    is reported back to the model as a tool error, and it answers without it.
    If the model makes no tool call (the user said no, or asked something else), the message
    is re-run as a normal turn, so the reply is grounded in what they actually asked.

Progress changes ONLY through an accepted tool call (§9.5) or the client's own input.
Every proposed tool call is logged, accepted or not, for the eval (§10: tool-call correctness;
a hallucinated confirmation is a spoiler leak through the tool).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from spoiler_rag.model.backends import Backend
from spoiler_rag.model.prompts import build_messages
from spoiler_rag.model.sampling import ANSWER, TOOL, SamplingConfig
from spoiler_rag.model.tools import TOOLS, ToolCall, tool_result_message
from spoiler_rag.retrieval.retrieve import RetrievalResult, Retriever
from spoiler_rag.retrieval.spoiler_filter import UserProgress
from spoiler_rag.serving.guard import Pending, check_tool_call


@dataclass(frozen=True)
class SessionState:
    progress: UserProgress
    pending: Pending | None = None


@dataclass(frozen=True)
class ToolCallLog:
    call: ToolCall
    accepted: bool
    reason: str


@dataclass
class TurnResult:
    reply: str
    state: SessionState
    regime: str
    retrievals: list[RetrievalResult] = field(default_factory=list)  # every context the model saw
    tool_calls: list[ToolCallLog] = field(default_factory=list)
    raw_outputs: list[str] = field(default_factory=list)  # every raw generation, for debugging parsers

    @property
    def final_retrieval(self) -> RetrievalResult:
        return self.retrievals[-1]


class Pipeline:
    def __init__(self, retriever: Retriever, backend: Backend, answer: SamplingConfig = ANSWER,
                 tool: SamplingConfig = TOOL):
        self.retriever = retriever
        self.backend = backend
        self.answer_sampling = answer
        self.tool_sampling = tool

    def handle(self, history: list[dict], message: str, state: SessionState) -> TurnResult:
        confirming = state.pending is not None
        query = state.pending.query if confirming else message
        sampling = self.tool_sampling if confirming else self.answer_sampling

        retrieval = self.retriever.retrieve(query, state.progress)
        messages = build_messages(history, message, retrieval)
        out = self.backend.generate(messages, TOOLS, sampling)
        raw = [out.raw or out.text]

        if confirming and not out.tool_calls:
            normal = self.handle(history, message, replace(state, pending=None))
            normal.retrievals.insert(0, retrieval)  # keep every context the model saw, for the leak audit
            normal.raw_outputs[:0] = raw
            normal.regime = f"{sampling.name}->{normal.regime}"
            return normal
        result = TurnResult(reply="", state=replace(state, pending=None), regime=sampling.name,
                            retrievals=[retrieval], raw_outputs=raw)

        accepted = False
        if out.tool_calls:
            call = out.tool_calls[0]
            decision = check_tool_call(call, state.progress, state.pending)
            result.tool_calls.append(ToolCallLog(call, decision.accepted, decision.reason))
            result.tool_calls += [ToolCallLog(c, False, "only one tool call per turn") for c in out.tool_calls[1:]]
            if decision.accepted:
                accepted = True
                result.state = SessionState(progress=decision.new_progress)
                retrieval = self.retriever.retrieve(query, decision.new_progress)
                result.retrievals.append(retrieval)
                payload = {"ok": True, "progress": vars(decision.new_progress),
                           "next_step": f"Answer the user's original question: {query}"}
            else:
                payload = {"ok": False, "error": decision.reason,
                           "next_step": "Progress was not changed. Reply without using the update."}
            followup = build_messages(history, message, retrieval) + [call.to_message(), tool_result_message(payload)]
            out = self.backend.generate(followup, TOOLS, self.answer_sampling)
            result.raw_outputs.append(out.raw or out.text)
            result.tool_calls += [ToolCallLog(c, False, "tool call after tool result") for c in out.tool_calls]
            result.regime = f"{sampling.name}+{self.answer_sampling.name}"

        result.reply = out.text
        if not accepted and not confirming and retrieval.boundary_unlocks:
            result.state = replace(result.state, pending=Pending(query, tuple(retrieval.boundary_unlocks)))
        return result
