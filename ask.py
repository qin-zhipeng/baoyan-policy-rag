from __future__ import annotations

import argparse
import sys
from pathlib import Path

from baoyan_rag.config import Settings
from baoyan_rag.generation import answer_question, format_answer
from baoyan_rag.retrieval import Retriever


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask a question against the local policy index")
    parser.add_argument("--question", "-q", required=True)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="Discard retrieved chunks below this relevance score",
    )
    parser.add_argument("--offline", action="store_true", help="Skip all model calls")
    parser.add_argument("--rerank", action="store_true", help="Enable optional LLM reranking")
    args = parser.parse_args()
    settings = Settings.from_env(index_dir=args.index)
    if args.offline:
        settings.embeddings_enabled = False
    try:
        retriever = Retriever.load(settings.index_dir)
        result = answer_question(
            args.question,
            retriever,
            settings,
            top_k=args.top_k,
            min_score=args.min_score,
            use_llm=not args.offline,
            rerank=args.rerank,
        )
    except Exception as exc:
        print(f"ask failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(format_answer(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

