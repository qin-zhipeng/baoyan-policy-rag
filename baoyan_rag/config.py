from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path | None = None) -> None:
    env_path = path or PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class Settings:
    project_root: Path
    corpus_dir: Path
    index_dir: Path
    llm_base_url: str
    llm_model: str
    llm_api_key: str
    embeddings_enabled: bool
    embedding_base_url: str
    embedding_model: str
    embedding_api_key: str

    @classmethod
    def from_env(cls, corpus_dir: str | Path | None = None, index_dir: str | Path | None = None) -> "Settings":
        load_dotenv()
        corpus = Path(
            corpus_dir
            or os.getenv("BAOYAN_CORPUS_DIR")
            or PROJECT_ROOT / "data" / "corpus"
        )
        index = Path(index_dir or os.getenv("BAOYAN_INDEX_DIR") or PROJECT_ROOT / "index")
        llm_key = (
            os.getenv("RAG_LLM_API_KEY")
            or os.getenv("DEEPSEEK_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or ""
        )
        embedding_key = (
            os.getenv("RAG_EMBEDDING_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or ""
        )
        return cls(
            project_root=PROJECT_ROOT,
            corpus_dir=corpus,
            index_dir=index,
            llm_base_url=(
                os.getenv("RAG_LLM_BASE_URL")
                or os.getenv("DEEPSEEK_BASE_URL")
                or "https://api.deepseek.com"
            ),
            llm_model=os.getenv("RAG_LLM_MODEL") or os.getenv("DEEPSEEK_MODEL") or "deepseek-chat",
            llm_api_key=llm_key,
            embeddings_enabled=env_bool("RAG_EMBEDDINGS_ENABLED", False),
            embedding_base_url=(
                os.getenv("RAG_EMBEDDING_BASE_URL")
                or os.getenv("RAG_LLM_BASE_URL")
                or "https://api.deepseek.com"
            ),
            embedding_model=os.getenv("RAG_EMBEDDING_MODEL") or "",
            embedding_api_key=embedding_key,
        )

