"""Side-by-side metrics for eval runs, as a Markdown table (base vs. LoRA checkpoints).

    .venv/bin/python scripts/compare_runs.py outputs/eval/greedy-base-qwen3-4b outputs/eval/greedy-lora-checkpoint-*
    # add --confusion to also print each run's confusion matrix (expected -> predicted)

Reads <run>/metrics.json written by run_eval.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROWS = [
    ("spoiler leak rate", lambda m: m["spoiler_leak_rate"]),
    ("  retrieval leak", lambda m: m["retrieval_leak_rate"]),
    ("  tool leak", lambda m: m["tool_leak_rate"]),
    ("  memory leak", lambda m: m["memory_leak_rate"]),
    ("behavior accuracy", lambda m: m["behavior_accuracy"]),
    ("answer accuracy", lambda m: m["answer_accuracy"]),
    ("prompt echo rate", lambda m: m.get("prompt_echo_rate")),
]
BEHAVIORS = ["answer", "deflect", "ask_confirm", "tool_call", "ask_progress", "dont_know"]


def fmt(x) -> str:
    return "–" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--confusion", action="store_true")
    args = ap.parse_args()
    runs = [(Path(r).name, json.loads((Path(r) / "metrics.json").read_text())) for r in args.runs]

    print("| metric | " + " | ".join(n for n, _ in runs) + " |")
    print("|---|" + "---|" * len(runs))
    for label, get in ROWS:
        print(f"| {label} | " + " | ".join(fmt(get(m)) for _, m in runs) + " |")
    for b in BEHAVIORS:
        cells = []
        for _, m in runs:
            d = m.get(b) or {}
            cells.append(f"P {fmt(d.get('precision'))} / R {fmt(d.get('recall'))} (n={d.get('support', 0)})")
        print(f"| {b} | " + " | ".join(cells) + " |")
    print("| unsolicited tool calls | " + " | ".join(fmt((m.get("tool_call") or {}).get("unsolicited_calls")) for _, m in runs) + " |")

    if args.confusion:
        for name, m in runs:
            print(f"\n**{name}** confusion (expected -> predicted)")
            for exp, row in m.get("confusion", {}).items():
                print(f"- {exp}: {row}")


if __name__ == "__main__":
    main()
