"""Training questions (Step 7): one row per question, grounded in one or two gold chunks.

Row format (annotations/train/questions/*.jsonl):
    {"id": "tq-ch014-p02-1", "question": "...?", "gold_chunks": ["ch014-p02"],
     "answer": "1-3 plain sentences using only the gold chunk's facts.",
     "answer_keywords": ["Mars"]}
Out-of-scope rows (nothing in the corpus answers them; target behavior dont_know) have
"gold_chunks": [], "answer": "" and "answer_keywords": [].

The rows are Claude-generated (synthetic): mark them so in the dataset card. `validate()` is the
mechanical half of the quality check: it can't tell whether an answer is *true*, only that its
keywords come from the gold chunk and that it doesn't look like a restraint reply or prompt echo.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from spoiler_rag.eval.judge import heuristic_judge, is_prompt_echo
from spoiler_rag.train.splits import Holdout

MAX_ANSWER_WORDS = 70
MAX_QUESTION_WORDS = 30
_UNIT_NUMBER = re.compile(r"\b(chapter|episode|ch\.|ep\.)\s*\d+", re.IGNORECASE)
_MARKDOWN = re.compile(r"[*#`|]|^\s*[-•]\s", re.MULTILINE)


@dataclass(frozen=True)
class TrainQuestion:
    id: str
    question: str
    gold_chunks: list[str] = field(default_factory=list)
    answer: str = ""
    answer_keywords: list[str] = field(default_factory=list)

    @property
    def out_of_scope(self) -> bool:
        return not self.gold_chunks

    @classmethod
    def from_dict(cls, d: dict) -> "TrainQuestion":
        unknown = set(d) - {"id", "question", "gold_chunks", "answer", "answer_keywords"}
        if unknown:
            raise ValueError(f"{d.get('id')}: unknown fields {sorted(unknown)}")
        return cls(d["id"], d["question"], list(d.get("gold_chunks", [])), d.get("answer", ""),
                   list(d.get("answer_keywords", [])))


def load_questions(paths: list[str | Path]) -> list[TrainQuestion]:
    out = []
    for p in paths:
        for n, line in enumerate(Path(p).read_text().splitlines(), 1):
            if line.strip() and not line.lstrip().startswith("//"):
                try:
                    out.append(TrainQuestion.from_dict(json.loads(line)))
                except (json.JSONDecodeError, KeyError, ValueError) as e:
                    raise ValueError(f"{p}:{n}: {e}") from e
    return out


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", text.lower()))


def jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / len(ta | tb) if ta | tb else 0.0


def validate(questions: list[TrainQuestion], chunk_text: dict[str, str], holdout: Holdout,
             eval_questions: list[str] = (), dup_threshold: float = 0.6) -> list[str]:
    """Problems as human-readable strings (empty list = all good)."""
    problems, seen = [], {}
    for q in questions:
        def bad(msg):
            problems.append(f"{q.id}: {msg}")

        if q.id in seen:
            bad("duplicate id")
        seen[q.id] = q
        if not q.question.strip().endswith("?"):
            bad("question must end with '?'")
        if len(q.question.split()) > MAX_QUESTION_WORDS:
            bad(f"question longer than {MAX_QUESTION_WORDS} words")
        if _UNIT_NUMBER.search(q.question):
            bad("question names a chapter/episode number")
        if q.out_of_scope:
            if q.answer or q.answer_keywords:
                bad("out-of-scope rows have no answer or keywords")
            continue
        if len(q.gold_chunks) > 2:
            bad("at most 2 gold chunks")
        for g in q.gold_chunks:
            if g not in chunk_text:
                bad(f"unknown gold chunk {g}")
            elif holdout.is_held_out(g):
                bad(f"gold chunk {g} is held out ({holdout.split_of(g)})")
        a = q.answer.strip()
        if not a:
            bad("empty answer")
            continue
        if "\n" in a or _MARKDOWN.search(a):
            bad("answer must be plain text on one line (no markdown)")
        if len(a.split()) > MAX_ANSWER_WORDS:
            bad(f"answer longer than {MAX_ANSWER_WORDS} words")
        if _UNIT_NUMBER.search(a):
            bad("answer names a chapter/episode number")
        if is_prompt_echo(a):
            bad("answer mentions the prompt (context/withheld/instructions)")
        if heuristic_judge(a) != "answer":
            bad(f"answer is judged as {heuristic_judge(a)!r}, not 'answer' (rephrase)")
        if not 1 <= len(q.answer_keywords) <= 3:
            bad("need 1-3 answer_keywords")
        gold_text = " ".join(chunk_text.get(g, "") for g in q.gold_chunks).lower()
        for k in q.answer_keywords:
            if k.lower() not in a.lower():
                bad(f"keyword {k!r} not in the answer")
            if k.lower() not in gold_text:
                bad(f"keyword {k!r} not in the gold chunk text")
    for q in questions:
        for e in eval_questions:
            if jaccard(q.question, e) >= dup_threshold:
                problems.append(f"{q.id}: too close to an eval question: {e!r}")
    norm = {}
    for q in questions:
        key = " ".join(sorted(_tokens(q.question)))
        if key in norm:
            problems.append(f"{q.id}: same question as {norm[key]}")
        norm.setdefault(key, q.id)
    return problems
