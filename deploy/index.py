from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
# Cloud functions do not run pip install; dependencies ship with the code.
sys.path.insert(0, str(ROOT / "vendor"))

import serve
from baoyan_rag.config import Settings
from baoyan_rag.generation import answer_question
from baoyan_rag.retrieval import Retriever

WEB_FILE = ROOT / "web" / "index.html"
GATEWAY_PREFIX = "/policy"

_settings: Settings | None = None
_retriever: Retriever | None = None
_meta: dict[str, Any] | None = None


def _state() -> tuple[Settings, Retriever, dict[str, Any]]:
    """Load the index once per warm instance; cold start pays the ~10s cost."""
    global _settings, _retriever, _meta
    if _retriever is None:
        _settings = Settings.from_env(index_dir=ROOT / "index")
        _settings.embeddings_enabled = False
        _retriever = Retriever.load(_settings.index_dir)
        _meta = serve._meta_payload(
            _retriever,
            bool(_settings.llm_api_key),
            _settings.corpus_dir.is_dir(),
        )
    return _settings, _retriever, _meta


def _response(
    status: int,
    body: Any,
    content_type: str = "application/json; charset=utf-8",
) -> dict[str, Any]:
    if not isinstance(body, str):
        body = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
    return {
        "isBase64Encoded": False,
        "statusCode": status,
        "headers": {
            "Content-Type": content_type,
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
        "body": body,
    }


def _decode_body(event: dict[str, Any]) -> dict[str, Any]:
    raw = event.get("body") or ""
    if event.get("isBase64Encoded"):
        raw = base64.b64decode(raw).decode("utf-8", errors="replace")
    try:
        value = json.loads(raw) if raw else {}
    except (ValueError, TypeError):
        value = {}
    return value if isinstance(value, dict) else {}


def _ask(payload: dict[str, Any]) -> tuple[int, Any]:
    question_value = payload.get("question")
    if not isinstance(question_value, str) or not question_value.strip():
        return 400, {"error": "question 不能为空"}
    question = question_value.strip()

    def optional(field: str) -> str | None:
        value = payload.get(field)
        if value is None or value == "":
            return None
        if isinstance(value, int) and not isinstance(value, bool):
            value = str(value)
        if not isinstance(value, str):
            raise ValueError(f"{field} 必须是字符串或 null")
        return value.strip() or None

    try:
        school = optional("school")
        year = optional("year")
    except ValueError as exc:
        return 400, {"error": str(exc)}

    top_k = payload.get("top_k", 8)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 50:
        return 400, {"error": "top_k 必须是 1 到 50 之间的整数"}
    min_score = payload.get("min_score", 0.0)
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)):
        return 400, {"error": "min_score 必须是数字"}

    started = time.perf_counter()
    settings, retriever, _ = _state()
    scoped_school, missing_school = serve._resolve_school_scope(retriever, question, school)
    if missing_school:
        result = serve._school_refusal_result(question, missing_school, len(retriever.schools))
    else:
        filtered = serve.FilteredRetriever(retriever, school=scoped_school, year=year)
        result = answer_question(
            question,
            filtered,  # type: ignore[arg-type]
            settings,
            top_k=top_k,
            min_score=float(min_score),
            use_llm=bool(settings.llm_api_key),
            rerank=False,
        )
        if scoped_school and not result.hits:
            result = serve._school_refusal_result(
                question, scoped_school, len(retriever.schools)
            )
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    return 200, serve._answer_payload(result, elapsed_ms)


def main(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """CloudBase HTTP function entry (event-mode, handler: index.main)."""
    del context
    try:
        path = event.get("path") or "/"
        method = (event.get("httpMethod") or "GET").upper()
        # The gateway may forward /policy/api/ask or strip the prefix to /api/ask.
        if path == GATEWAY_PREFIX:
            path = "/"
        elif path.startswith(GATEWAY_PREFIX + "/"):
            path = path[len(GATEWAY_PREFIX) :]

        if method == "GET" and path in ("/", "/index.html"):
            return _response(200, WEB_FILE.read_text(encoding="utf-8"), "text/html; charset=utf-8")
        if method == "GET" and path == "/api/meta":
            return _response(200, _state()[2])
        if method == "POST" and path == "/api/ask":
            status, body = _ask(_decode_body(event))
            return _response(status, body)
        if method == "GET" and path == "/api/doc":
            # Original documents stay on the local machine; never expose them here.
            return _response(404, {"error": "原文仅在本机可用"})
        return _response(404, {"error": "接口不存在"})
    except Exception:
        return _response(500, {"error": "内部服务错误"})
