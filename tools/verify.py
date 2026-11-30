from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run(*args: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, *args]
    print("$", " ".join(command), flush=True)
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.stdout:
        print(result.stdout.rstrip())
    if result.stderr:
        print(result.stderr.rstrip(), file=sys.stderr)
    if result.returncode:
        raise SystemExit(result.returncode)
    return result


def main() -> int:
    run("-m", "pytest", "-q")
    with tempfile.TemporaryDirectory(prefix="baoyan-rag-verify-") as temp:
        temporary_root = Path(temp)
        corpus = temporary_root / "corpus"
        index = temporary_root / "index"
        shutil.copytree(PROJECT_ROOT / "examples", corpus)
        run(
            "ingest.py",
            "--data",
            str(corpus),
            "--index",
            str(index),
            "--force",
        )
        result = run(
            "ask.py",
            "--index",
            str(index),
            "--question",
            "云岭大学英语六级和绩点要求是什么？",
            "--top-k",
            "3",
            "--min-score",
            "0",
            "--offline",
        )
        if "[1]" not in result.stdout or "（源文件：" not in result.stdout:
            raise SystemExit("verify failed: end-to-end answer has no readable citation")
        if "得分 -" in result.stdout:
            raise SystemExit("verify failed: answer included an irrelevant negative-score citation")

        refusal = run(
            "ask.py",
            "--index",
            str(index),
            "--question",
            "火星基地的招生名额是多少？",
            "--top-k",
            "3",
            "--min-score",
            "100",
            "--offline",
        )
        if "在现有语料中没有找到与" not in refusal.stdout:
            raise SystemExit("verify failed: all-filtered result did not refuse from corpus scope")
        if "引用来源：" in refusal.stdout:
            raise SystemExit("verify failed: refusal included citations")
    print("verify passed: pytest + examples ingest/ask")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
