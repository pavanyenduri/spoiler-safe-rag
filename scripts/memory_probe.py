"""Memory probe for choosing the base model (GPU, decision_steps §13 Step 0 / §10).

Asks each candidate model lore questions with NO retrieved context and records what it already
knows from pretraining: more knowledge means more possible memory leaks. Also records load time,
peak GPU memory and generation speed (the L4 is bandwidth-bound).

    python scripts/memory_probe.py --models Qwen/Qwen2.5-7B-Instruct Qwen/Qwen3-4B \
        --chat-template-kwargs '{"enable_thinking": false}'
    python scripts/memory_probe.py --models <8B model> --load-4bit

Questions: one per line in --questions (default annotations/probe_questions.txt; '#' = comment).
Writes outputs/probe/<model>.jsonl and prints a summary. Read the answers yourself: whether an
answer is correct is something you judge against the wiki.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path


def load_questions(path: str) -> list[str]:
    return [line.strip() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def probe(model_id: str, questions: list[str], load_4bit: bool, template_kwargs: dict,
          max_new_tokens: int) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    quant = None
    if load_4bit:
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto",
                                                 quantization_config=quant, low_cpu_mem_usage=True)
    model.eval()
    load_s = time.perf_counter() - t0

    rows, tokens, gen_s = [], 0, 0.0
    for q in questions:
        inputs = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                         return_tensors="pt", return_dict=True, **template_kwargs).to(model.device)
        t = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        dt = time.perf_counter() - t
        n = out.shape[1] - inputs["input_ids"].shape[1]
        tokens, gen_s = tokens + n, gen_s + dt
        answer = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        rows.append({"question": q, "answer": answer, "new_tokens": n, "seconds": round(dt, 2)})
        print(f"\nQ: {q}\nA: {answer}")

    summary = {
        "model": model_id, "load_4bit": load_4bit, "chat_template_kwargs": template_kwargs,
        "load_seconds": round(load_s, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "tokens_per_second": round(tokens / gen_s, 1) if gen_s else None,
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"summary": summary, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--questions", default="annotations/probe_questions.txt")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--chat-template-kwargs", default="{}", help="JSON, e.g. '{\"enable_thinking\": false}'")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--out-dir", default="outputs/probe")
    args = ap.parse_args()

    questions = load_questions(args.questions)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for model_id in args.models:
        print(f"\n===== {model_id} =====")
        result = probe(model_id, questions, args.load_4bit, json.loads(args.chat_template_kwargs),
                       args.max_new_tokens)
        path = out_dir / f"{model_id.replace('/', '__')}{'-4bit' if args.load_4bit else ''}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in [result["summary"], *result["rows"]]))
        summaries.append(result["summary"])
        print(f"-> {path}")
    print("\n" + json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
