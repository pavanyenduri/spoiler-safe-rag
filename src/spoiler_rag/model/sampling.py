"""Two sampling regimes (decision_steps §9.4).

- TOOL: greedy decoding. Used on the turn right after the model asked "have you finished X?",
  the only turn on which the guard will accept a tool call. Tool arguments must be exact, and
  sampling noise there turns into wrong episode numbers.
- ANSWER: moderate temperature with nucleus sampling, for natural prose on every other turn.

The pipeline knows which regime applies *before* generating, because it knows whether a
confirmation is pending (serving/pipeline.py).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SamplingConfig:
    name: str
    temperature: float
    top_p: float = 1.0
    max_new_tokens: int = 384
    repetition_penalty: float = 1.0

    @property
    def do_sample(self) -> bool:
        return self.temperature > 0

    def generate_kwargs(self) -> dict:
        """Keyword arguments for transformers' `model.generate()`."""
        kw = {"max_new_tokens": self.max_new_tokens, "do_sample": self.do_sample,
              "repetition_penalty": self.repetition_penalty}
        if self.do_sample:
            kw.update(temperature=self.temperature, top_p=self.top_p)
        return kw


TOOL = SamplingConfig("tool", temperature=0.0, max_new_tokens=128)
ANSWER = SamplingConfig("answer", temperature=0.7, top_p=0.9, max_new_tokens=384, repetition_penalty=1.05)
# Eval-only (D34): greedy answers, so one run per model is deterministic and base vs. LoRA is
# compared without sampling noise. Serving keeps ANSWER.
GREEDY_ANSWER = SamplingConfig("answer-greedy", temperature=0.0, max_new_tokens=384, repetition_penalty=1.05)
