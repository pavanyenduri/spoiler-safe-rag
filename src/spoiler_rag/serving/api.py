"""HTTP API (FastAPI).

POST /chat
    {"message": "...", "conversation": [{"role": "user"|"assistant", "content": "..."}],
     "progress": {"episode": 12, "chapter": null},
     "pending": null | {"query": "...", "unlocks": [{"episode": 13, "chapter": null}]}}
 -> {"reply": "...", "progress": {...}, "pending": {...}|null, "regime": "answer",
     "tool_calls": [{"name", "arguments", "accepted", "reason"}],
     "sources": [{"id", "title", "source_page"}], "withheld": {"next": true, "later": false}}

The API is stateless: the client sends back `progress` and `pending` from the last response.
A client could forge them, but progress is the user's own claim anyway, so forging only spoils
the forger. The server-side guarantee is that spoiler TEXT only reaches the model through
is_allowed() under whatever progress the request states.

GET /health -> {"status": "ok", "chunks": N}
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from spoiler_rag.retrieval.spoiler_filter import UserProgress
from spoiler_rag.serving.guard import Pending
from spoiler_rag.serving.pipeline import Pipeline, SessionState


class ProgressModel(BaseModel):
    episode: int | None = Field(default=None, ge=0)
    chapter: int | None = Field(default=None, ge=0)

    def to_progress(self) -> UserProgress:
        return UserProgress(episode=self.episode, chapter=self.chapter)


class PendingModel(BaseModel):
    query: str
    unlocks: list[ProgressModel]


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation: list[Message] = Field(default_factory=list, max_length=50)
    progress: ProgressModel = Field(default_factory=ProgressModel)
    pending: PendingModel | None = None


def create_app(pipeline: Pipeline):
    from fastapi import FastAPI

    app = FastAPI(title="spoiler-safe-rag", version="0.1.0",
                  description="Spoiler-safe lore assistant. Unofficial fan project.")

    @app.get("/health")
    def health():
        return {"status": "ok", "chunks": len(pipeline.retriever.index)}

    @app.post("/chat")
    def chat(req: ChatRequest):
        pending = None
        if req.pending:
            pending = Pending(req.pending.query, tuple(u.to_progress() for u in req.pending.unlocks))
        state = SessionState(progress=req.progress.to_progress(), pending=pending)
        history = [m.model_dump() for m in req.conversation]
        turn = pipeline.handle(history, req.message, state)
        final = turn.final_retrieval
        return {
            "reply": turn.reply,
            "progress": vars(turn.state.progress),
            "pending": None if turn.state.pending is None else {
                "query": turn.state.pending.query,
                "unlocks": [vars(u) for u in turn.state.pending.unlocks],
            },
            "regime": turn.regime,
            "tool_calls": [
                {"name": t.call.name, "arguments": t.call.arguments, "accepted": t.accepted, "reason": t.reason}
                for t in turn.tool_calls
            ],
            "sources": [  # CC BY-SA attribution for the facts used
                {"id": c.item.id, "title": c.item.title, "source_page": c.item.chunk.source_page}
                for c in final.allowed
            ],
            "withheld": {  # presence only, like the prompt (D28)
                "next": any(n.is_boundary for n in final.withheld),
                "later": any(not n.is_boundary for n in final.withheld),
            },
        }

    return app
