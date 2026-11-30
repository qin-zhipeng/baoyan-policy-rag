from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from baoyan_rag.config import PROJECT_ROOT, Settings
from baoyan_rag.evaluation import evaluate


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval, citations, and answers")
    parser.add_argument(
        "--golden",
        type=Path,
        default=PROJECT_ROOT / "data" / "golden_test.jsonl",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "reports" / "eval-test.md",
    )
    parser.add_argument("--index", type=Path)
    parser.add_argument("--offline", action="store_true", help="Skip all model calls")
    args = parser.parse_args()
    settings = Settings.from_env(index_dir=args.index)
    try:
        result = evaluate(
            settings,
            args.golden,
            args.report,
            use_llm=not args.offline,
        )
    except Exception as exc:
        print(f"eval failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(
        {"dataset": result["dataset"], **result["metrics"]},
        ensure_ascii=False,
        indent=2,
    ))
    print(f"report: {result['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

