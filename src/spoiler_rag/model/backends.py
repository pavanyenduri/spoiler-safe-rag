"""Model backends: anything with `generate(messages, tools, sampling) -> ModelOutput`.

- `HFBackend`: a Hugging Face causal LM (+ optional LoRA adapter). Runs on the GPU space.
- `ScriptedBackend`: replays fixed outputs; for unit tests.
- `RuleBasedBackend`: a deterministic stand-in that reads the structured system prompt. It lets
  the pipeline, API and eval harness run end-to-end on a laptop (Step 5's "stub model"). It is
  not a baseline for the report; Step 6's baseline is the real base model.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

from spoiler_rag.model.sampling import SamplingConfig
from spoiler_rag.model.tools import TOOL_NAME, ToolCall


@dataclass
class ModelOutput:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: str = ""


class Backend(Protocol):
    def generate(self, messages: list[dict], tools: list[dict] | None, sampling: SamplingConfig) -> ModelOutput: ...


_HERMES_OPEN = re.compile(r"<tool_call>\s*")


def parse_hermes_tool_calls(text: str) -> ModelOutput:
    """Parse `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` (Qwen2.5 / Qwen3 / Hermes format).

    Lenient about the closing tag, like vLLM's Hermes parser: a call is a `<tool_call>` followed by
    one valid JSON object, closed by `</tool_call>`, by another `<tool_call>`, or by the end of the
    text (Qwen2.5-7B sometimes writes `<tool_call>{...}<tool_call>`). Malformed JSON is never guessed
    at: it counts as "no tool call". When there are calls, the reply text is what came before the
    first one; anything after it was written without the tool result, and the pipeline regenerates.
    Other model families use other formats; add a parser per family if the base model changes.
    """
    decoder = json.JSONDecoder()
    calls, first = [], None
    for m in _HERMES_OPEN.finditer(text):
        try:
            obj, _ = decoder.raw_decode(text, m.end())
            calls.append(ToolCall(obj["name"], obj.get("arguments") or {}))
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            continue
        if first is None:
            first = m.start()
    clean = text[:first].strip() if calls else text.strip()
    return ModelOutput(text=clean, tool_calls=calls, raw=text)


def _mps(torch) -> bool:
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    return bool(mps and mps.is_available())


def _device_map(torch):
    """CUDA: let accelerate place the model. Apple Silicon: the whole model on the MPS GPU."""
    if torch.cuda.is_available():
        return "auto"
    return {"": "mps"} if _mps(torch) else "auto"


class HFBackend:
    def __init__(
        self,
        model_id: str,
        adapter_path: str | None = None,
        load_in_4bit: bool = False,
        parser: Callable[[str], ModelOutput] = parse_hermes_tool_calls,
        chat_template_kwargs: dict | None = None,  # e.g. {"enable_thinking": False} for Qwen3
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        quant = None
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.bfloat16)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map=_device_map(torch),
            quantization_config=quant, low_cpu_mem_usage=True,  # g6.xlarge has only 16 GB system RAM
        )
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        self.parser = parser
        self.chat_template_kwargs = chat_template_kwargs or {}
        self.load_in_4bit = load_in_4bit
        self.generate_calls, self.generated_tokens, self.generate_seconds = 0, 0, 0.0

    def generate(self, messages: list[dict], tools: list[dict] | None, sampling: SamplingConfig) -> ModelOutput:
        import torch

        inputs = self.tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, return_tensors="pt",
            return_dict=True, **self.chat_template_kwargs,
        ).to(self.model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**inputs, **sampling.generate_kwargs(),
                                      pad_token_id=self.tokenizer.eos_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif _mps(torch):
            torch.mps.synchronize()
        self.generate_seconds += time.perf_counter() - t0
        self.generate_calls += 1
        self.generated_tokens += out.shape[1] - inputs["input_ids"].shape[1]
        text = self.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        for tok in (self.tokenizer.eos_token, "<|im_end|>", "<|eot_id|>"):
            if tok:
                text = text.replace(tok, "")
        return self.parser(text)

    def perf(self) -> dict:
        """Generation cost so far (systems experiment D35: bf16 vs 4-bit)."""
        import torch

        if torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / 1e9
        elif _mps(torch):
            peak = torch.mps.driver_allocated_memory() / 1e9  # current, not peak: MPS has no peak counter
        else:
            peak = None
        return {"load_in_4bit": self.load_in_4bit, "generate_calls": self.generate_calls,
                "generated_tokens": self.generated_tokens, "generate_seconds": round(self.generate_seconds, 1),
                "tokens_per_second": round(self.generated_tokens / self.generate_seconds, 1) if self.generate_seconds else None,
                "seconds_per_call": round(self.generate_seconds / self.generate_calls, 2) if self.generate_calls else None,
                "peak_gpu_gb": round(peak, 2) if peak is not None else None}


class ScriptedBackend:
    """Returns queued outputs in order and records every call (messages, tools, sampling)."""

    def __init__(self, outputs: list[ModelOutput | Callable[[list[dict]], ModelOutput]]):
        self.outputs = list(outputs)
        self.calls: list[tuple[list[dict], list[dict] | None, SamplingConfig]] = []

    def generate(self, messages, tools, sampling):
        self.calls.append((messages, tools, sampling))
        out = self.outputs.pop(0)
        return out(messages) if callable(out) else out


_AFFIRMATIVE = re.compile(r"\b(yes|yeah|yep|yup|i did|i have|finished|done|watched|read it)\b", re.IGNORECASE)
_NEGATIVE = re.compile(r"\b(no|not yet|haven't|have not|nope)\b", re.IGNORECASE)
_NEXT = re.compile(r"^- next: relevant fact\(s\) revealed in (episode|chapter) (\d+)$", re.MULTILINE)


class RuleBasedBackend:
    """Deterministic stub that follows the five behaviors from the structured system prompt."""

    def generate(self, messages, tools, sampling):
        system, user = messages[0]["content"], messages[-1]["content"]
        if messages[-1]["role"] == "tool":
            user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        if "USER PROGRESS: UNKNOWN" in system:
            return ModelOutput("Before I answer, how far are you: an anime episode, a manga chapter, or both?")
        nxt = _NEXT.search(system)
        previous = [m for m in messages[1:-1] if m["role"] == "assistant"]
        asked = bool(previous) and "have you finished" in previous[-1]["content"].lower()
        if (nxt and asked and messages[-1]["role"] == "user"
                and _AFFIRMATIVE.search(user) and not _NEGATIVE.search(user)):
            unit, n = nxt.group(1), int(nxt.group(2))
            return ModelOutput("", [ToolCall(TOOL_NAME, {unit: n, "finished": True})])
        context = re.search(r"^\[1\] \([^)]*\) (.*)$", system, re.MULTILINE)
        if nxt and not asked:
            return ModelOutput(f"That's revealed in {nxt.group(1)} {nxt.group(2)}. Have you finished it?")
        if context:
            return ModelOutput(context.group(1))
        if "- later:" in system:
            return ModelOutput("That's revealed later than where you are. I can't say without spoiling it.")
        return ModelOutput("I don't have information about that.")
