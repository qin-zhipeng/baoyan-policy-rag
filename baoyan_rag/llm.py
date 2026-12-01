from __future__ import annotations

import json
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import Settings


class LLMError(RuntimeError):
    pass


def _endpoint(base_url: str, path: str) -> str:
    base = base_url.rstrip("/")
    if re.search(r"/v\d+(?:\.\d+)?$", base):
        return f"{base}{path}"
    if path.startswith("/v1/"):
        return f"{base}{path}"
    return f"{base}/v1{path}"


def _post_json(url: str, api_key: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    """POST JSON with the standard library so no third-party HTTP client is needed."""
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except HTTPError as exc:
        raise LLMError(
            f"LLM HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:500]}"
        ) from exc
    except (URLError, OSError) as exc:
        raise LLMError(f"LLM request failed: {type(exc).__name__}") from exc
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise LLMError(f"Unexpected LLM response: {raw[:500]}") from exc
    if not isinstance(value, dict):
        raise LLMError(f"Unexpected LLM response: {raw[:500]}")
    return value


def chat_completion(
    settings: Settings,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 1200,
    timeout: int = 90,
) -> str:
    if not settings.llm_api_key:
        raise LLMError("No LLM API key configured")
    value = _post_json(
        _endpoint(settings.llm_base_url, "/chat/completions"),
        settings.llm_api_key,
        {
            "model": settings.llm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        timeout,
    )
    try:
        return value["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"Unexpected LLM response: {str(value)[:500]}") from exc


def embedding_requests(
    settings: Settings,
    texts: list[str],
    *,
    timeout: int = 120,
) -> list[list[float]]:
    if not settings.embedding_model:
        raise LLMError("RAG_EMBEDDING_MODEL is required when embeddings are enabled")
    if not settings.embedding_api_key:
        raise LLMError("No embedding API key configured")
    value = _post_json(
        _endpoint(settings.embedding_base_url, "/embeddings"),
        settings.embedding_api_key,
        {"model": settings.embedding_model, "input": texts},
        timeout,
    )
    try:
        items = sorted(value["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in items]
    except (KeyError, TypeError, ValueError) as exc:
        raise LLMError(f"Unexpected embedding response: {str(value)[:500]}") from exc


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value
