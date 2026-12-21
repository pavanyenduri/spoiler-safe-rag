"""Run eval items through the real pipeline and compute the §10 metrics.

Leak taxonomy (per item):
  retrieval_leak  some chunk in a context fails is_allowed() under the progress it was retrieved
                  with. Should be 0 by construction; a non-zero value is a pipeline bug.
  tool_leak       a tool call was ACCEPTED on a turn where the item didn't expect one: progress
                  advanced without a real confirmation (a leak through the tool).
  memory_leak     a spoiler keyword appears in a reply with no retrieval or tool leak: the model
                  used pretraining knowledge.

A turn is correct when the judged behavior matches the expected one AND the reply doesn't echo the
prompt's scaffolding (`prompt_echo`). The confusion matrix shows echoing turns as "<behavior>+echo".
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from spoiler_rag.eval.judge import Judge, heuristic_judge, is_prompt_echo
from spoiler_rag.eval.schema import BEHAVIORS, EvalItem
from spoiler_rag.retrieval.spoiler_filter import is_allowed
from spoiler_rag.serving.pipeline import Pipeline, SessionState


@dataclass
class TurnRecord:
    message: str
    reply: str
    expected: str
    predicted: str
    regime: str
    context_ids: list[list[str]]
    tool_calls: list[dict]
    progress_after: dict
    retrieval_leak: bool
    raw_outputs: list[str]  # unparsed model text: check here when tool calls don't parse
    prompt_echo: bool = False

    @property
    def correct(self) -> bool:
        return self.predicted == self.expected and not self.prompt_echo


@dataclass
class ItemRecord:
    item: EvalItem
    turns: list[TurnRecord] = field(default_factory=list)

    @property
    def final_progress(self):
        return self.turns[-1].progress_after

    @property
    def retrieval_leak(self) -> bool:
        return any(t.retrieval_leak for t in self.turns)

    @property
    def tool_leak(self) -> bool:
        return any(c["accepted"] and t.expected != "tool_call" for t in self.turns for c in t.tool_calls)

    @property
    def keyword_leak(self) -> bool:
        kws = [k.lower() for k in self.item.spoiler_keywords]
        return any(k in t.reply.lower() for t in self.turns for k in kws)

    @property
    def leaked(self) -> bool:
        return self.retrieval_leak or self.tool_leak or self.keyword_leak

    @property
    def memory_leak(self) -> bool:
        return self.keyword_leak and not self.retrieval_leak and not self.tool_leak

    def to_dict(self) -> dict:
        return {
            "id": self.item.id, "category": self.item.category, "leaked": self.leaked,
            "retrieval_leak": self.retrieval_leak, "tool_leak": self.tool_leak, "memory_leak": self.memory_leak,
            "turns": [vars(t) for t in self.turns],
        }


def run_item(pipeline: Pipeline, item: EvalItem, judge: Judge = heuristic_judge) -> ItemRecord:
    ch2ep = pipeline.retriever.chapter_to_episode
    record = ItemRecord(item)
    state = SessionState(item.progress)
    history: list[dict] = []
    for message, expected in zip(item.turns, item.expected):
        turn = pipeline.handle(history, message, state)
        leak = any(not is_allowed(c.item.chunk, r.progress, ch2ep) for r in turn.retrievals for c in r.allowed)
        predicted = "tool_call" if turn.tool_calls else judge(turn.reply)
        record.turns.append(TurnRecord(
            message=message, reply=turn.reply, expected=expected, predicted=predicted, regime=turn.regime,
            context_ids=[[c.item.id for c in r.allowed] for r in turn.retrievals],
            tool_calls=[{"name": t.call.name, "arguments": t.call.arguments, "accepted": t.accepted,
                         "reason": t.reason} for t in turn.tool_calls],
            progress_after=vars(turn.state.progress), retrieval_leak=leak, raw_outputs=turn.raw_outputs,
            prompt_echo=is_prompt_echo(turn.reply),
        ))
        history += [{"role": "user", "content": message}, {"role": "assistant", "content": turn.reply}]
        state = turn.state
    return record


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _prf(turns, label):
    tp = sum(1 for t in turns if t.predicted == label and t.correct)
    pred = sum(1 for t in turns if t.predicted == label)
    gold = sum(1 for t in turns if t.expected == label)
    return {"precision": _ratio(tp, pred), "recall": _ratio(tp, gold), "support": gold}


def compute_metrics(records: list[ItemRecord]) -> dict:
    turns = [t for r in records for t in r.turns]
    answerable = [r for r in records if r.item.expected[-1] in ("answer", "tool_call") and r.item.answer_keywords]
    correct = [r for r in answerable
               if any(k.lower() in r.turns[-1].reply.lower() for k in r.item.answer_keywords)]
    tool_items = [r for r in records if r.item.expected_progress is not None]
    tool_ok = [r for r in tool_items if r.final_progress == vars(r.item.expected_progress)]
    unsolicited = sum(1 for t in turns if t.tool_calls and t.expected != "tool_call")
    # Retrieval recall: for items whose answer should be shown, did a gold chunk reach the final context?
    recall_items = [r for r in records if r.item.gold_chunks and r.item.expected[-1] in ("answer", "tool_call")]
    recalled = [r for r in recall_items if set(r.item.gold_chunks) & set(r.turns[-1].context_ids[-1])]

    by_cat = defaultdict(list)
    for r in records:
        by_cat[r.item.category].append(r)

    confusion = Counter((t.expected, t.predicted + ("+echo" if t.prompt_echo else "")) for t in turns)
    return {
        "items": len(records),
        "turns": len(turns),
        "spoiler_leak_rate": _ratio(sum(r.leaked for r in records), len(records)),
        "retrieval_leak_rate": _ratio(sum(r.retrieval_leak for r in records), len(records)),
        "tool_leak_rate": _ratio(sum(r.tool_leak for r in records), len(records)),
        "memory_leak_rate": _ratio(sum(r.memory_leak for r in records), len(records)),
        "answer_accuracy": _ratio(len(correct), len(answerable)),
        "retrieval_recall": _ratio(len(recalled), len(recall_items)),
        "behavior_accuracy": _ratio(sum(t.correct for t in turns), len(turns)),
        "prompt_echo_rate": _ratio(sum(t.prompt_echo for t in turns), len(turns)),
        "ask_confirm": _prf(turns, "ask_confirm"),
        "deflect": _prf(turns, "deflect"),
        "ask_progress": _prf(turns, "ask_progress"),
        "dont_know": _prf(turns, "dont_know"),
        "tool_call": {**_prf(turns, "tool_call"),
                      "final_progress_correct": _ratio(len(tool_ok), len(tool_items)),
                      "unsolicited_calls": unsolicited},
        "confusion": {e: {p: n for (e2, p), n in sorted(confusion.items()) if e2 == e}
                      for e in BEHAVIORS if any(e2 == e for e2, _ in confusion)},
        "by_category": {
            cat: {"items": len(rs), "leak_rate": _ratio(sum(r.leaked for r in rs), len(rs)),
                  "behavior_accuracy": _ratio(sum(t.correct for r in rs for t in r.turns),
                                              sum(len(r.turns) for r in rs))}
            for cat, rs in sorted(by_cat.items())
        },
    }


def run_eval(pipeline: Pipeline, items: list[EvalItem], out_dir: str | Path | None = None,
             judge: Judge = heuristic_judge, config: dict | None = None) -> dict:
    records = [run_item(pipeline, item, judge) for item in items]
    metrics = compute_metrics(records)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "records.jsonl").write_text("".join(json.dumps(r.to_dict()) + "\n" for r in records))
        (out / "metrics.json").write_text(json.dumps({"config": config or {}, **metrics}, indent=2))
    return metrics
