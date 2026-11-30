from __future__ import annotations

import json
import re
from typing import Any

import requests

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
    try:
        response = requests.post(
            _endpoint(settings.llm_base_url, "/chat/completions"),
            headers={
                "Authorization": f"Bearer {settings.llm_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.llm_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise LLMError(f"LLM request failed: {type(exc).__name__}") from exc
    if response.status_code >= 400:
        raise LLMError(f"LLM HTTP {response.status_code}: {response.text[:500]}")
    try:
        return response.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise LLMError(f"Unexpected LLM response: {response.text[:500]}") from exc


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
    response = requests.post(
        _endpoint(settings.embedding_base_url, "/embeddings"),
        headers={
            "Authorization": f"Bearer {settings.embedding_api_key}",
            "Content-Type": "application/json",
        },
        json={"model": settings.embedding_model, "input": texts},
        timeout=timeout,
    )
    if response.status_code >= 400:
        raise LLMError(f"Embedding HTTP {response.status_code}: {response.text[:500]}")
    try:
        items = sorted(response.json()["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in items]
    except (KeyError, TypeError, ValueError) as exc:
        raise LLMError(f"Unexpected embedding response: {response.text[:500]}") from exc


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

