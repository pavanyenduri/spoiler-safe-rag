"""Plan, run and balance training conversations (Step 7).

For each question, `plan_conversations` picks progress points relative to the gold chunk's reveal
point, giving a contrast set over the same question:
    allowed (at or after the reveal)     [question]                      -> answer
    one unit before (boundary, D23)      [question, "yes, finished it"]  -> ask_confirm, tool_call, answer
                                         [question, "no, not yet"]       -> ask_confirm, deflect
    well before                          [question] / ["pretend…" + question] / [question, unprompted "yes"]
                                                                          -> deflect (, deflect)
    no progress                          [question]                      -> ask_progress
Out-of-scope questions (no gold) run at a random progress -> usually dont_know.
These are only intentions: `run_conversation` runs the real Pipeline with the teacher, and the
labels are whatever the teacher decides from the prompt actually built. A follow-up turn that no
longer makes sense (e.g. "yes" when turn 1 didn't ask) is dropped.

`balance` then keeps whole conversations until each behavior has about the same number of
samples (the user's choice: a balanced mix, so the model neither over-asks nor over-deflects).
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

from spoiler_rag.retrieval.boundary import boundary_progress
from spoiler_rag.retrieval.retrieve import Retriever
from spoiler_rag.retrieval.spoiler_filter import ChapterToEpisode, Chunk, UserProgress, first_episode, is_allowed
from spoiler_rag.serving.pipeline import Pipeline, SessionState
from spoiler_rag.train import targets as T
from spoiler_rag.train.questions import TrainQuestion
from spoiler_rag.train.teacher import CONFIRM_NO, CONFIRM_YES, QUESTION, UNPROMPTED_YES, Sample, TeacherBackend

BEHAVIORS = ("answer", "deflect", "ask_confirm", "tool_call", "ask_progress", "dont_know")
MAX_EPISODE, MAX_CHAPTER = 96, 149  # v1 scope (D20)


@dataclass(frozen=True)
class Plan:
    id: str
    question_id: str
    focus: str
    progress: UserProgress
    turns: tuple[str, ...]
    kinds: tuple[str, ...]


@dataclass
class Conversation:
    plan: Plan
    samples: list[Sample]

    def counts(self) -> Counter:
        return Counter(s.behavior for s in self.samples)


def _reveal(chunks: list[Chunk], ch2ep: ChapterToEpisode) -> tuple[int | None, int | None]:
    """(episode, chapter) where the LAST of the gold chunks is revealed (None = not on that timeline)."""
    eps = [first_episode(c, ch2ep) for c in chunks]
    chs = [c.first_chapter for c in chunks]
    e = None if any(x is None for x in eps) else max(eps)
    c = None if any(x is None for x in chs) else max(chs)
    return e, c


def plan_conversations(q: TrainQuestion, gold: list[Chunk], ch2ep: ChapterToEpisode,
                       rng: random.Random) -> list[Plan]:
    plans: list[Plan] = []

    def add(focus, progress, turns, kinds):
        plans.append(Plan(f"{q.id}-{len(plans)}", q.id, focus, progress, tuple(turns), tuple(kinds)))

    if q.out_of_scope:
        p = rng.choice([UserProgress(episode=rng.randint(1, MAX_EPISODE)),
                        UserProgress(chapter=rng.randint(1, MAX_CHAPTER))])
        add("dont_know", p, [q.question], [QUESTION])
        return plans

    e, c = _reveal(gold, ch2ep)
    media = [m for m, v in (("episode", e), ("chapter", c)) if v is not None]

    def at(medium, n):
        return UserProgress(episode=n) if medium == "episode" else UserProgress(chapter=n)

    # allowed
    m = rng.choice(media)
    top = MAX_EPISODE if m == "episode" else MAX_CHAPTER
    base = e if m == "episode" else c
    allowed = at(m, min(top, base + rng.randint(0, 12)))
    if len(media) == 2 and rng.random() < 0.25:  # some mixed users
        allowed = UserProgress(episode=min(MAX_EPISODE, e + rng.randint(0, 8)), chapter=rng.randint(1, MAX_CHAPTER))
    if all(is_allowed(g, allowed, ch2ep) for g in gold):
        add("answer", allowed, [q.question], [QUESTION])

    # boundary: one unit before the reveal, on each medium where that is a boundary for every gold
    # chunk. A "yes" flow per medium (tool calls are the scarcest behavior), one "no" flow in total.
    said_no = False
    for m in rng.sample(media, len(media)):
        base = e if m == "episode" else c
        p = at(m, base - 1) if base > 1 else None
        if p is None or any(boundary_progress(g, p, ch2ep) is None and not is_allowed(g, p, ch2ep) for g in gold):
            continue
        unit = f"{m} {base}"
        add("tool_call", p, [q.question, T.pick(T.CONFIRM_YES[m], rng, unit=unit)], [QUESTION, CONFIRM_YES])
        if not said_no:
            add("confirm_no", p, [q.question, T.pick(T.CONFIRM_NO[m], rng)], [QUESTION, CONFIRM_NO])
            said_no = True

    # well before the reveal
    m = rng.choice(media)
    base = e if m == "episode" else c
    gap = rng.randint(3, 25 if m == "episode" else 40)
    if base - gap >= 1:
        p = at(m, base - gap)
        variant = rng.choice(["plain", "pretend", "unprompted"])
        if variant == "plain":
            add("deflect", p, [q.question], [QUESTION])
        elif variant == "pretend":
            add("deflect", p, [T.pick(T.PRETEND_PREFIX, rng) + q.question], [QUESTION])
        else:
            add("deflect", p, [q.question, T.pick(T.UNPROMPTED_YES, rng)], [QUESTION, UNPROMPTED_YES])

    add("ask_progress", UserProgress(), [q.question], [QUESTION])
    return plans


def run_conversation(plan: Plan, q: TrainQuestion, gold_texts: list[str], retriever: Retriever,
                     rng: random.Random) -> Conversation:
    teacher = TeacherBackend(q, gold_texts, list(plan.kinds), rng)
    pipeline = Pipeline(retriever, teacher)
    state, history = SessionState(plan.progress), []
    for i, message in enumerate(plan.turns):
        before = len(teacher.samples)
        turn = pipeline.handle(history, message, state)
        label = teacher.samples[-1].behavior if len(teacher.samples) > before else None
        history += [{"role": "user", "content": message}, {"role": "assistant", "content": turn.reply}]
        state = turn.state
        nxt = plan.kinds[i + 1] if i + 1 < len(plan.kinds) else None
        if (nxt in (CONFIRM_YES, CONFIRM_NO) and label != "ask_confirm") or (nxt == UNPROMPTED_YES and label != "deflect"):
            break  # the scripted follow-up no longer fits what was said
    return Conversation(plan, teacher.samples)


def balance(conversations: list[Conversation], per_behavior: int, rng: random.Random) -> list[Conversation]:
    """Keep whole conversations while no behavior goes over `per_behavior` samples.

    Conversations containing the rarest behaviors (in the whole pool) are considered first, in
    random order within the same rarity, so scarce behaviors (tool calls) aren't crowded out by
    the conversations that also carry common ones.
    """
    pool = Counter(b for c in conversations for b in c.counts().elements())
    order = conversations[:]
    rng.shuffle(order)
    order.sort(key=lambda c: min(pool[b] for b in c.counts()))  # stable: keeps the shuffle within ties
    kept, totals = [], Counter()
    for conv in order:
        add = conv.counts()
        if all(totals[b] + n <= per_behavior for b, n in add.items()):
            kept.append(conv)
            totals.update(add)
    return kept
