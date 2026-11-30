from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from baoyan_rag.config import Settings
from baoyan_rag.index_store import build_index


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest and index a policy corpus")
    parser.add_argument(
        "--data",
        "--corpus",
        dest="corpus_dir",
        type=Path,
        help="Corpus root (--corpus is kept as a compatibility alias)",
    )
    parser.add_argument("--index", type=Path, help="Index directory")
    parser.add_argument("--force", action="store_true", help="Ignore the hash manifest")
    parser.add_argument(
        "--embeddings",
        action="store_true",
        help="Build optional OpenAI-compatible embeddings",
    )
    args = parser.parse_args()
    settings = Settings.from_env(args.corpus_dir, args.index)
    try:
        report = build_index(settings, force=args.force, build_embeddings=args.embeddings or None)
    except Exception as exc:
        print(f"ingest failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

