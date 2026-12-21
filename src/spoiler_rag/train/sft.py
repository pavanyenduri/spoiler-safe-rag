"""Turn training samples into token ids + labels for LoRA SFT (Step 8).

Each sample's `messages` is the exact prompt the serving Pipeline built, plus the target
assistant message. To train in exactly the inference format:

- render the prompt with the model's chat template and `add_generation_prompt=True`, the same
  call HFBackend.generate makes (same tools, same template kwargs, e.g. enable_thinking=False);
- render prompt + target; the target text is whatever follows the prompt (for Qwen3 that
  includes nothing before the reply, because the empty think block is already in the prompt);
- tokenize the two parts separately, as at inference (the prompt is tokenized alone and the
  model generates from there), and put loss only on the target, up to and including <|im_end|>.

If the full render doesn't start with the prompt render, the template treats the last turn
differently at train and inference time. That's a train/serve mismatch, so it raises.
"""

from __future__ import annotations

from spoiler_rag.train.questions import TrainQuestion
from spoiler_rag.train.teacher import context_block

IGNORE = -100
END = "<|im_end|>"


class TemplateMismatch(ValueError):
    pass


def render_example(tokenizer, messages: list[dict], tools: list[dict] | None,
                   template_kwargs: dict | None = None) -> tuple[list[int], list[int]]:
    kw = template_kwargs or {}
    prompt = tokenizer.apply_chat_template(messages[:-1], tools=tools, add_generation_prompt=True,
                                           tokenize=False, **kw)
    full = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, **kw)
    if not full.startswith(prompt):
        raise TemplateMismatch("full render does not start with the generation prompt")
    target = full[len(prompt):]
    end = target.find(END)
    if end >= 0:
        target = target[: end + len(END)]
    if not target.strip():
        raise TemplateMismatch("empty target")
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
    return p_ids + t_ids, [IGNORE] * len(p_ids) + t_ids


def is_ambiguous_dont_know(record: dict, question: TrainQuestion | None) -> bool:
    """A dont_know sample whose question's answer keywords all appear in CONTEXT.

    The teacher says "answer" only when the gold chunk is in CONTEXT, but a neighbouring chunk
    may state the same fact. Such a label could teach "I don't know" with the answer in view,
    so these samples are dropped (16 of 166 in the first real build).
    """
    if record.get("behavior") != "dont_know" or question is None or not question.answer_keywords:
        return False
    ctx = context_block(record["messages"][0]["content"]).lower()
    return all(k.lower() in ctx for k in question.answer_keywords)


def collate(batch: list[dict], pad_id: int) -> dict:
    """Right-pad a batch of {"input_ids", "labels"} lists into tensors."""
    import torch

    n = max(len(b["input_ids"]) for b in batch)
    ids = [b["input_ids"] + [pad_id] * (n - len(b["input_ids"])) for b in batch]
    labels = [b["labels"] + [IGNORE] * (n - len(b["labels"])) for b in batch]
    mask = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels), "attention_mask": torch.tensor(mask)}
