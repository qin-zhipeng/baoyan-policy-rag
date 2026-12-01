from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from baoyan_rag.config import PROJECT_ROOT, Settings
from baoyan_rag.generation import AnswerResult, answer_question
from baoyan_rag.models import RetrievalHit
from baoyan_rag.retrieval import Retriever


DEFAULT_PORT = 8765
MAX_REQUEST_BYTES = 1024 * 1024
WEB_DIR = Path(__file__).resolve().parent / "web"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "index"


class RequestError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class FilteredRetriever:
    """Apply exact metadata filters before the final top-k cut."""

    def __init__(
        self,
        retriever: Retriever,
        *,
        school: str | None,
        year: str | None,
    ) -> None:
        self.retriever = retriever
        self.school = school
        self.year = year
        self.chunks = retriever.chunks

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        query_embedding: list[float] | None = None,
        one_per_source: bool = False,
    ) -> list[RetrievalHit]:
        return self.retriever.search(
            query,
            top_k=top_k,
            query_embedding=query_embedding,
            one_per_source=one_per_source,
            school=self.school,
            years=[self.year] if self.year else None,
        )


def _meta_payload(
    retriever: Retriever,
    llm_ready: bool,
    corpus_available: bool,
) -> dict[str, Any]:
    school_counts = Counter(chunk.school for chunk in retriever.chunks if chunk.school)
    year_counts = Counter(
        year
        for chunk in retriever.chunks
        for year in chunk.year_terms
        if re.fullmatch(r"(?:19|20)\d{2}", year)
    )
    schools = [
        school
        for school, _ in sorted(
            school_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]
    years = [
        year
        for year, _ in sorted(
            year_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]
    return {
        "schools": schools,
        "years": years,
        "chunks": len(retriever.chunks),
        "files": len({chunk.source for chunk in retriever.chunks}),
        "llm_ready": llm_ready,
        "corpus_available": corpus_available,
    }


def _is_refusal(answer: str) -> bool:
    normalized = re.sub(r"\s+", "", answer)
    return any(
        marker in normalized
        for marker in (
            "在现有语料中没有找到",
            "无法从当前政策库中确认",
            "材料不足",
            "无法确认",
            "未找到",
        )
    )


def _school_refusal_result(
    question: str,
    school: str,
    school_count: int,
) -> AnswerResult:
    return AnswerResult(
        question=question,
        answer=(
            f"当前语料未收录{school}（库内共 {school_count} 所院校），"
            "无法回答该校政策；如需，请补充该校文件后重新入库。"
        ),
        hits=[],
        mode="extractive",
    )


def _resolve_school_scope(
    retriever: Retriever,
    question: str,
    requested_school: str | None,
) -> tuple[str | None, str | None]:
    if requested_school:
        resolved = retriever.resolve_school(requested_school)
        if resolved is None:
            return None, requested_school
        return resolved, None

    known, unknown = retriever.recognize_schools(question)
    if unknown:
        return None, unknown[0]
    if len(known) == 1:
        return known[0], None
    return None, None


def _citation_payload(hit: RetrievalHit, number: int) -> dict[str, Any]:
    chunk = hit.chunk
    page = ""
    if chunk.page_number is not None:
        page_end = chunk.page_end_number or chunk.page_number
        page = (
            f"第{chunk.page_number}页"
            if page_end == chunk.page_number
            else f"第{chunk.page_number}-{page_end}页"
        )
    return {
        "n": number,
        "title": chunk.title,
        "school": chunk.school,
        "college": chunk.college,
        "section": chunk.heading,
        "page": page,
        "source": chunk.source,
        "score": hit.score,
        "text": chunk.text,
    }


def _answer_payload(result: AnswerResult, elapsed_ms: int) -> dict[str, Any]:
    refused = not result.hits or _is_refusal(result.answer)
    answer = result.answer
    if result.mode == "extractive":
        answer = f"原文片段模式：{answer}"
    return {
        "answer": answer,
        "mode": result.mode,
        "refused": refused,
        "elapsed_ms": elapsed_ms,
        "citations": (
            []
            if refused
            else [
                _citation_payload(hit, number)
                for number, hit in enumerate(result.hits, start=1)
            ]
        ),
    }


class AppRequestHandler(BaseHTTPRequestHandler):
    server: "AppHTTPServer"
    server_version = "BaoyanRAGLocal/1.0"
    sys_version = ""

    def _send_bytes(
        self,
        status: HTTPStatus,
        body: bytes,
        content_type: str,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_error_json(self, status: HTTPStatus, message: str) -> None:
        self._send_json(status, {"error": message})

    def _read_json_body(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise RequestError(HTTPStatus.LENGTH_REQUIRED, "缺少 Content-Length")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Content-Length 无效") from exc
        if length < 0:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Content-Length 无效")
        if length > MAX_REQUEST_BYTES:
            raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "请求体超过 1MB 限制")
        raw_body = self.rfile.read(length)
        try:
            value = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RequestError(HTTPStatus.BAD_REQUEST, "请求体不是合法 JSON") from exc
        if not isinstance(value, dict):
            raise RequestError(HTTPStatus.BAD_REQUEST, "请求体必须是 JSON 对象")
        return value

    def _serve_index(self) -> None:
        try:
            body = (WEB_DIR / "index.html").read_bytes()
        except OSError:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "前端文件不可读")
            return
        self._send_bytes(HTTPStatus.OK, body, "text/html; charset=utf-8")

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        if path == "/":
            self._serve_index()
        elif path == "/api/meta":
            self._send_json(HTTPStatus.OK, self.server.meta)
        elif path == "/api/doc":
            source = parse_qs(parsed.query).get("source", [""])[0]
            document = self.server.resolve_document(source)
            if document is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, "原文不存在或不可访问")
                return
            suffix = document.suffix.lower()
            content_type = {
                ".html": "text/html; charset=utf-8",
                ".htm": "text/html; charset=utf-8",
                ".md": "text/plain; charset=utf-8",
                ".pdf": "application/pdf",
            }.get(suffix, "application/octet-stream")
            try:
                body = document.read_bytes()
            except OSError:
                self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "原文读取失败")
                return
            self._send_bytes(HTTPStatus.OK, body, content_type)
        else:
            self._send_error_json(HTTPStatus.NOT_FOUND, "接口不存在")

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/ask":
            self._send_error_json(HTTPStatus.NOT_FOUND, "接口不存在")
            return
        started = time.perf_counter()
        try:
            payload = self._read_json_body()
            question_value = payload.get("question")
            if not isinstance(question_value, str) or not question_value.strip():
                raise RequestError(HTTPStatus.BAD_REQUEST, "question 不能为空")
            question = question_value.strip()

            school = self._optional_text(payload.get("school"), "school")
            year = self._optional_text(payload.get("year"), "year")
            top_k = self._top_k(payload.get("top_k", 6))
            min_score = self._min_score(payload.get("min_score", 0.0))

            scoped_school, missing_school = _resolve_school_scope(
                self.server.retriever,
                question,
                school,
            )
            if missing_school:
                result = _school_refusal_result(
                    question,
                    missing_school,
                    len(self.server.retriever.schools),
                )
            else:
                filtered_retriever = FilteredRetriever(
                    self.server.retriever,
                    school=scoped_school,
                    year=year,
                )
                result = answer_question(
                    question,
                    filtered_retriever,  # type: ignore[arg-type]
                    self.server.settings,
                    top_k=top_k,
                    min_score=min_score,
                    use_llm=bool(self.server.settings.llm_api_key),
                    rerank=False,
                )
                if scoped_school and not result.hits:
                    result = _school_refusal_result(
                        question,
                        scoped_school,
                        len(self.server.retriever.schools),
                    )
            elapsed_ms = round((time.perf_counter() - started) * 1000)
            self._send_json(HTTPStatus.OK, _answer_payload(result, elapsed_ms))
        except RequestError as exc:
            self._send_error_json(exc.status, exc.message)
        except Exception:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "内部服务错误")

    @staticmethod
    def _optional_text(value: Any, field: str) -> str | None:
        if value is None or value == "":
            return None
        if isinstance(value, int) and not isinstance(value, bool):
            value = str(value)
        if not isinstance(value, str):
            raise RequestError(HTTPStatus.BAD_REQUEST, f"{field} 必须是字符串或 null")
        return value.strip() or None

    @staticmethod
    def _top_k(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise RequestError(HTTPStatus.BAD_REQUEST, "top_k 必须是整数")
        if not 1 <= value <= 50:
            raise RequestError(HTTPStatus.BAD_REQUEST, "top_k 必须在 1 到 50 之间")
        return value

    @staticmethod
    def _min_score(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RequestError(HTTPStatus.BAD_REQUEST, "min_score 必须是数字")
        return float(value)


class AppHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        index_dir: Path,
        settings: Settings | None = None,
    ) -> None:
        self.index_dir = index_dir
        self.settings = settings or Settings.from_env(index_dir=index_dir)
        self.retriever = Retriever.load(index_dir)
        self.meta = _meta_payload(
            self.retriever,
            bool(self.settings.llm_api_key),
            self.settings.corpus_dir.is_dir(),
        )
        super().__init__(server_address, AppRequestHandler)

    def resolve_document(self, source: str) -> Path | None:
        """Resolve a corpus-relative source path, rejecting traversal attempts."""
        if not source or "\x00" in source:
            return None
        root = self.settings.corpus_dir.resolve()
        try:
            candidate = (root / source).resolve()
        except OSError:
            return None
        if not candidate.is_relative_to(root):
            return None
        if candidate.suffix.lower() not in {".pdf", ".docx", ".md", ".html", ".htm"}:
            return None
        if not candidate.is_file():
            return None
        return candidate


def create_server(
    index_dir: Path = DEFAULT_INDEX_DIR,
    port: int = DEFAULT_PORT,
    settings: Settings | None = None,
    host: str | None = None,
) -> AppHTTPServer:
    bind_host = host or os.getenv("BAOYAN_HOST") or "127.0.0.1"
    return AppHTTPServer((bind_host, port), index_dir, settings)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local policy RAG web app")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_DIR)
    args = parser.parse_args()
    port = args.port if args.port is not None else int(os.getenv("PORT", DEFAULT_PORT))
    try:
        server = create_server(args.index, port)
    except Exception as exc:
        print(f"serve failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Local policy RAG: http://127.0.0.1:{server.server_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
