"""LoRA fine-tune of the base model on data/train (Step 8).

    # 1. render only: check the template, token lengths, one target per behavior (seconds, no GPU)
    .venv/bin/python scripts/train_lora.py --check
    # 2. train (bf16 LoRA, D30); saves --saves checkpoints, each with dev loss
    .venv/bin/python scripts/train_lora.py --out outputs/lora/run1

Loss is on the last assistant message only (sft.render_example). Each checkpoint dir is a PEFT
adapter: evaluate it with SSR_ADAPTER=<dir> scripts/run_eval.py.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spoiler_rag.model.tools import TOOLS  # noqa: E402
from spoiler_rag.train.questions import load_questions  # noqa: E402
from spoiler_rag.train.sft import TemplateMismatch, collate, is_ambiguous_dont_know, render_example  # noqa: E402

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load(path: str, questions: dict, tokenizer, kw: dict, max_len: int, log: collections.Counter) -> list[dict]:
    out = []
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if is_ambiguous_dont_know(r, questions.get(r["question_id"])):
            log["dropped: ambiguous dont_know"] += 1
            continue
        try:
            ids, labels = render_example(tokenizer, r["messages"], TOOLS, kw)
        except TemplateMismatch as e:
            log[f"dropped: {e}"] += 1
            continue
        if len(ids) > max_len:
            log["dropped: longer than --max-len"] += 1
            continue
        out.append({"input_ids": ids, "labels": labels, "behavior": r["behavior"], "id": r["id"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train/train.jsonl")
    ap.add_argument("--dev", default="data/train/dev.jsonl")
    ap.add_argument("--questions", default="annotations/train/questions/*.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--template-kwargs", default='{"enable_thinking": false}')
    ap.add_argument("--out", default="outputs/lora/run1")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--saves", type=int, default=2, help="checkpoints spread evenly over training")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="render and report only; no model, no GPU")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    kw = json.loads(args.template_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    questions = {q.id: q for q in load_questions(sorted(glob.glob(args.questions)))}
    log: collections.Counter = collections.Counter()
    train = load(args.train, questions, tokenizer, kw, args.max_len, log)
    dev = load(args.dev, questions, tokenizer, kw, args.max_len, log)

    lens = sorted(len(x["input_ids"]) for x in train)
    tokens = sum(lens)
    summary = {
        "train": len(train), "dev": len(dev), "dropped": dict(log),
        "train_behaviors": dict(collections.Counter(x["behavior"] for x in train)),
        "tokens_per_epoch": tokens, "len_median": statistics.median(lens),
        "len_p95": lens[int(0.95 * (len(lens) - 1))], "len_max": lens[-1],
        "target_tokens_mean": round(statistics.mean(sum(l != -100 for l in x["labels"]) for x in train), 1),
    }
    print(json.dumps(summary, indent=2))
    if args.check:
        seen = set()
        for x in train:
            if x["behavior"] in seen:
                continue
            seen.add(x["behavior"])
            target = tokenizer.decode([t for t in x["labels"] if t != -100])
            print(f"\n--- {x['behavior']} ({x['id']}) target:\n{target!r}")
        first = next(i for i, t in enumerate(train[0]["labels"]) if t != -100)
        prompt_tail = tokenizer.decode(train[0]["input_ids"][max(0, first - 40):first])
        print(f"\n--- end of a prompt (the model generates after this):\n{prompt_tail!r}")
        return

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0},
                                                 low_cpu_mem_usage=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=TARGET_MODULES, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    total_steps = math.ceil(math.ceil(len(train) / args.grad_accum) * args.epochs)
    every = max(1, math.ceil(total_steps / args.saves))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(json.dumps({**vars(args), **summary, "total_steps": total_steps,
                                                     "save_every": every}, indent=2))
    strip = lambda xs: [{"input_ids": x["input_ids"], "labels": x["labels"]} for x in xs]  # noqa: E731
    targs = TrainingArguments(
        output_dir=str(out), per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum, num_train_epochs=args.epochs, learning_rate=args.lr,
        lr_scheduler_type="cosine", warmup_steps=max(1, int(0.03 * total_steps)), logging_steps=5,
        eval_strategy="steps", eval_steps=every, save_strategy="steps", save_steps=every,
        bf16=True, report_to="none", remove_unused_columns=False, seed=args.seed,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=strip(train), eval_dataset=strip(dev),
                      data_collator=lambda b: collate(b, tokenizer.pad_token_id or tokenizer.eos_token_id))
    t0 = time.time()
    trainer.train()
    trainer.save_model(str(out / "final"))
    history = trainer.state.log_history
    (out / "log_history.json").write_text(json.dumps(history, indent=2))
    evals = [(h["step"], round(h["eval_loss"], 4)) for h in history if "eval_loss" in h]
    print(f"done in {(time.time() - t0) / 60:.1f} min; dev loss by step: {evals}")
    print(f"adapters: {sorted(str(p) for p in out.glob('checkpoint-*'))} + {out / 'final'}")


if __name__ == "__main__":
    main()
