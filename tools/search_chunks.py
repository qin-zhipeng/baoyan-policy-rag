from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Print matching indexed chunks")
    parser.add_argument("keyword", nargs="+")
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--index", type=Path, default=Path("index"))
    parser.add_argument("--source", default="")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in (args.index / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    for keyword in args.keyword:
        print(f"\n### {keyword}")
        count = 0
        for row in rows:
            if args.source and args.source not in row["source"]:
                continue
            text = row["text"]
            position = text.find(keyword)
            if position < 0:
                continue
            start = max(0, position - 120)
            end = min(len(text), position + 240)
            snippet = text if args.full else text[start:end]
            print(
                f"{row['source']} | page={row.get('page_number')} | "
                f"heading={row.get('heading')}\n{snippet!r}"
            )
            count += 1
            if count >= args.limit:
                break
        if not count:
            print("NOT FOUND")


if __name__ == "__main__":
    main()

