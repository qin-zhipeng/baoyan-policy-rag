from __future__ import annotations

import gzip
import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from typing import Any

from .bm25 import PreparedBM25, prepare_documents
from .chunking import make_child_chunks
from .config import Settings
from .llm import LLMError, embedding_requests
from .models import ChildChunk, ParsedDocument
from .parsing import parse_file
from .text import tokenize


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".html", ".htm"}
_NON_POLICY_PARTS = {"00_索引"}
_TITLE_YEAR_RE = re.compile(r"(?<!\d)(20\d{2})(?!\d)")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_json(path: Path, fallback: Any) -> Any:
    if not path.exists():
        return fallback
    return json.loads(path.read_text(encoding="utf-8"))


def _read_documents(path: Path) -> dict[str, ParsedDocument]:
    if not path.exists():
        return {}
    result: dict[str, ParsedDocument] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            document = ParsedDocument.from_dict(json.loads(line))
            result[document.source] = document
    return result


def _relative_source(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _unique_years(value: str) -> list[str]:
    return list(dict.fromkeys(_TITLE_YEAR_RE.findall(value)))


def _reconcile_title_year(document: ParsedDocument) -> dict[str, Any] | None:
    """Make the source filename's year authoritative and return any change."""
    # Archived policy HTML filenames carry a publication date (e.g. _2026-09-14),
    # not the policy cohort year. Rewriting the title year would corrupt "2027届".
    if document.extension in {"html", "htm"}:
        return None
    filename_years = _unique_years(PurePosixPath(document.source).name)
    title_years = _unique_years(document.title)
    if not filename_years or not title_years or title_years == filename_years:
        return None

    filename_year = filename_years[0]
    title_before = document.title
    title_after = _TITLE_YEAR_RE.sub(filename_year, title_before)
    document.title = title_after
    return {
        "source": document.source,
        "title_before": title_before,
        "title_after": title_after,
        "filename_year": filename_year,
        "filename_years": filename_years,
        "title_years": title_years,
    }


def _write_bm25(path: Path, chunks: list[ChildChunk]) -> None:
    prepared = prepare_documents(chunk.text for chunk in chunks)
    vocabulary = sorted(prepared.document_frequency)
    term_index = {term: index for index, term in enumerate(vocabulary)}
    compact: list[list[list[int]]] = []
    for counts in prepared.document_terms:
        compact.append(
            sorted([term_index[term], count] for term, count in counts.items())
        )
    payload = {
        "format": 1,
        "k1": 1.5,
        "b": 0.75,
        "average_length": prepared.average_length,
        "document_frequency": [prepared.document_frequency[term] for term in vocabulary],
        "vocabulary": vocabulary,
        "document_lengths": prepared.document_lengths,
        "documents": compact,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))


def load_bm25(path: Path) -> tuple[PreparedBM25, list[str]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    vocabulary = payload["vocabulary"]
    frequencies = payload["document_frequency"]
    document_terms: list[dict[str, int]] = []
    for compact in payload["documents"]:
        document_terms.append({vocabulary[index]: count for index, count in compact})
    prepared = PreparedBM25(
        document_terms=document_terms,
        document_lengths=payload["document_lengths"],
        document_frequency=dict(zip(vocabulary, frequencies, strict=True)),
        average_length=payload["average_length"],
        total_documents=len(document_terms),
    )
    return prepared, vocabulary


def _embedding_payload(settings: Settings, chunks: list[ChildChunk]) -> list[list[float]]:
    embeddings: list[list[float]] = []
    batch_size = 32
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        embeddings.extend(
            embedding_requests(settings, [chunk.text[:3000] for chunk in batch])
        )
    return embeddings


def build_index(
    settings: Settings,
    *,
    force: bool = False,
    build_embeddings: bool | None = None,
) -> dict[str, Any]:
    if not settings.corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {settings.corpus_dir}")
    started = time.perf_counter()
    index_dir = settings.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = index_dir / "manifest.json"
    documents_path = index_dir / "documents.jsonl"
    old_manifest = {} if force else _read_json(manifest_path, {})
    old_documents = {} if force else _read_documents(documents_path)

    files = sorted(
        (
            path
            for path in settings.corpus_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
            and not _NON_POLICY_PARTS.intersection(path.parts)
        ),
        key=lambda item: item.as_posix(),
    )
    documents: dict[str, ParsedDocument] = {}
    failures: list[dict[str, str]] = []
    scanned: list[dict[str, str]] = []
    unchanged = 0
    parsed = 0
    bytes_total = 0

    for path in files:
        source = _relative_source(path, settings.corpus_dir)
        bytes_total += path.stat().st_size
        try:
            digest = file_sha256(path)
        except OSError as exc:
            failures.append({"source": source, "error": f"HashError: {exc}"})
            continue
        previous = old_manifest.get(source, {})
        if not force and previous.get("sha256") == digest and source in old_documents:
            documents[source] = old_documents[source]
            unchanged += 1
            continue
        try:
            document = parse_file(path, source, digest)
        except Exception as exc:
            message = str(exc)
            category = "scanned_or_empty" if "No extractable text" in message else "parse_failure"
            item = {"source": source, "error": message}
            failures.append(item)
            if category == "scanned_or_empty":
                scanned.append(item)
            continue
        documents[source] = document
        parsed += 1

    title_year_conflicts: dict[str, dict[str, Any]] = {}
    for source in sorted(documents):
        document = documents[source]
        conflict = _reconcile_title_year(document)
        if conflict is None:
            conflict = old_manifest.get(source, {}).get("title_year_conflict")
        if conflict:
            title_year_conflicts[source] = conflict

    chunks: list[ChildChunk] = []
    for source in sorted(documents):
        document = documents[source]
        doc_id = hashlib.sha256(
            f"{source}\0{document.file_hash}".encode("utf-8")
        ).hexdigest()
        chunks.extend(make_child_chunks(document, doc_id))

    _write_jsonl(documents_path, [documents[source].to_dict() for source in sorted(documents)])
    _write_jsonl(index_dir / "parent_chunks.jsonl", [
        {
            "doc_id": hashlib.sha256(f"{document.source}\0{document.file_hash}".encode("utf-8")).hexdigest(),
            "source": document.source,
            "section_index": index,
            **asdict(section),
        }
        for document in (documents[source] for source in sorted(documents))
        for index, section in enumerate(document.sections)
    ])
    _write_jsonl(index_dir / "chunks.jsonl", [chunk.to_dict() for chunk in chunks])
    _write_bm25(index_dir / "bm25.json.gz", chunks)

    embedding_status = "disabled"
    use_embeddings = settings.embeddings_enabled if build_embeddings is None else build_embeddings
    if use_embeddings:
        try:
            vectors = _embedding_payload(settings, chunks)
            with gzip.open(index_dir / "embeddings.json.gz", "wt", encoding="utf-8") as handle:
                json.dump(
                    {"model": settings.embedding_model, "vectors": vectors},
                    handle,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            embedding_status = f"built:{len(vectors)}"
        except LLMError as exc:
            embedding_status = f"failed:{exc}"
    elif (index_dir / "embeddings.json.gz").exists():
        (index_dir / "embeddings.json.gz").unlink()

    manifest: dict[str, dict[str, Any]] = {}
    for source, document in documents.items():
        entry = {
            "sha256": document.file_hash,
            "title": document.title,
            "extension": document.extension,
            "parser": document.parser,
            "sections": len(document.sections),
        }
        if source in title_year_conflicts:
            entry["title_year_conflict"] = title_year_conflicts[source]
        manifest[source] = entry
    _write_json(manifest_path, manifest)

    extension_counts = Counter(document.extension for document in documents.values())
    parser_counts = Counter(document.parser for document in documents.values())
    report = {
        "corpus_dir": str(settings.corpus_dir),
        "files_discovered": len(files),
        "files_parsed_this_run": parsed,
        "files_unchanged": unchanged,
        "files_indexed": len(documents),
        "files_without_usable_text": len(failures),
        "files_scanned_or_empty": len(scanned),
        "files_hard_failed": len(failures) - len(scanned),
        "failures": failures,
        "scanned_or_empty": scanned,
        "extension_counts": dict(sorted(extension_counts.items())),
        "parser_counts": dict(sorted(parser_counts.items())),
        "parents": sum(len(document.sections) for document in documents.values()),
        "children": len(chunks),
        "extracted_characters": sum(
            len(section.text)
            for document in documents.values()
            for section in document.sections
        ),
        "children_under_400_chars": sum(len(chunk.text) < 400 for chunk in chunks),
        "children_over_700_chars": sum(len(chunk.text) > 700 for chunk in chunks),
        "title_year_conflicts": [
            title_year_conflicts[source] for source in sorted(title_year_conflicts)
        ],
        "source_bytes": bytes_total,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "embedding_status": embedding_status,
    }
    _write_json(index_dir / "ingest_report.json", report)
    return report

