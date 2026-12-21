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
from pathlib import Path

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
    pipeline = build_pipeline(settings)
    metrics = run_eval(pipeline, items, args.out, config={**dataclasses.asdict(settings), "items": args.items})
    perf = getattr(pipeline.backend, "perf", None)
    if perf:  # HF backend only: generation speed and peak GPU memory, added to metrics.json
        path = Path(args.out) / "metrics.json"
        saved = json.loads(path.read_text())
        saved["perf"] = metrics["perf"] = perf()
        path.write_text(json.dumps(saved, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("confusion", "by_category")}, indent=2))
    print(f"records and metrics -> {args.out}")


if __name__ == "__main__":
    main()
