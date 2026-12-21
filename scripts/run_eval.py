"""Run the eval harness (Steps 5, 6, 8, 11).

    python scripts/run_eval.py --items annotations/eval/validation.jsonl --out outputs/eval/baseline

Pipeline settings come from SSR_* env vars (spoiler_rag/serving/factory.py), and they are saved
into metrics.json so every number can be traced to its config. Tune on validation only; run the
test split only for final numbers (§7.4).
"""

from __future__ import annotations

import argparse
import dataclasses
import json

from spoiler_rag.eval.harness import run_eval
from spoiler_rag.eval.schema import load_items
from spoiler_rag.serving.factory import Settings, build_pipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    settings = Settings()
    items = load_items(args.items)
    metrics = run_eval(build_pipeline(settings), items, args.out,
                       config={**dataclasses.asdict(settings), "items": args.items})
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("confusion", "by_category")}, indent=2))
    print(f"records and metrics -> {args.out}")


if __name__ == "__main__":
    main()
