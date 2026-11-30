from __future__ import annotations

import gzip
import json
import math
import re
from pathlib import Path, PurePosixPath

from .bm25 import PreparedBM25, minmax_normalize, score_query
from .models import ChildChunk, RetrievalHit
from .text import extract_years, tokenize


_SCHOOL_RE = re.compile(r"[\u4e00-\u9fff]{2,18}(?:大学|学院|学校|研究院)")
_SCHOOL_ALIASES = {
    "南农": "南京农业大学",
    "川农": "四川农业大学",
    "华师": "华东师范大学",
    "华东师大": "华东师范大学",
    "浙大": "浙江大学",
    "首师大": "首都师范大学",
    "法大": "中国政法大学",
    "中国政法": "中国政法大学",
    "上理": "上海理工大学",
}
_COLLEGE_SUFFIX_RE = re.compile(r"(?:大学|学院|学校|研究院|研究所|学系|系)$")
_COLLEGE_NOISE_RE = re.compile(r"(?:科学|技术|工程)")


def _college_core(value: str) -> str:
    value = _COLLEGE_SUFFIX_RE.sub("", value.strip())
    return _COLLEGE_NOISE_RE.sub("", value)


class Retriever:
    def __init__(
        self,
        chunks: list[ChildChunk],
        bm25: PreparedBM25,
        embeddings: list[list[float]] | None = None,
    ) -> None:
        self.chunks = chunks
        self.bm25 = bm25
        self.embeddings = embeddings
        self.schools = sorted({chunk.school for chunk in chunks if chunk.school}, key=len, reverse=True)
        self.colleges = sorted(
            {chunk.college for chunk in chunks if chunk.college not in {"", "校级", "各院系所"}},
            key=len,
            reverse=True,
        )

    @classmethod
    def load(cls, index_dir: Path) -> "Retriever":
        from .index_store import load_bm25

        chunks_path = index_dir / "chunks.jsonl"
        bm25_path = index_dir / "bm25.json.gz"
        if not chunks_path.exists() or not bm25_path.exists():
            raise FileNotFoundError(f"Index is incomplete in {index_dir}; run ingest.py first")
        chunks: list[ChildChunk] = []
        with chunks_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    chunks.append(ChildChunk.from_dict(json.loads(line)))
        bm25, _ = load_bm25(bm25_path)
        embeddings: list[list[float]] | None = None
        embedding_path = index_dir / "embeddings.json.gz"
        if embedding_path.exists():
            with gzip.open(embedding_path, "rt", encoding="utf-8") as handle:
                embeddings = json.load(handle)["vectors"]
            if len(embeddings) != len(chunks):
                embeddings = None
        return cls(chunks, bm25, embeddings)

    def _school_hits(self, query: str) -> list[str]:
        explicit = set(_SCHOOL_RE.findall(query))
        explicit.update(school for school in self.schools if school and school in query)
        explicit.update(
            school
            for alias, school in _SCHOOL_ALIASES.items()
            if alias in query and school in self.schools
        )
        return sorted(explicit, key=len, reverse=True)

    def _college_hits(self, query: str) -> list[str]:
        result = []
        for college in self.colleges:
            core = _college_core(college)
            if college in query or (len(core) >= 2 and core in query):
                result.append(college)
        return result

    def _heuristic(
        self,
        query: str,
        chunk: ChildChunk,
        query_tokens: set[str],
    ) -> float:
        score = 0.0
        schools = self._school_hits(query)
        if schools:
            if chunk.school and any(school in chunk.school or chunk.school in school for school in schools):
                score += 0.55
            elif chunk.school:
                score -= 0.20
        colleges = self._college_hits(query)
        if colleges and chunk.college not in {"", "校级", "各院系所"}:
            chunk_core = _college_core(chunk.college)
            if any(
                college == chunk.college
                or (
                    len(chunk_core) >= 2
                    and chunk_core in _college_core(college)
                )
                for college in colleges
            ):
                score += 0.50
            else:
                score -= 0.30
        query_years = set(extract_years(query))
        if query_years:
            if query_years & set(chunk.year_terms) or any(year in chunk.text for year in query_years):
                score += 0.16
        title_tokens = set(tokenize(chunk.title))
        if title_tokens:
            score += 0.16 * len(query_tokens & title_tokens) / len(title_tokens)
        if "推荐" in query and ("推荐政策" in chunk.source or "推免" in chunk.text):
            score += 0.16
        if any(word in query for word in ("接收", "录取")) and "接收政策" in chunk.source:
            score += 0.16
        policy_intent = any(
            word in query
            for word in (
                "政策", "条件", "要求", "公式", "标准", "计算", "怎么", "如何",
                "多少", "上限", "加分", "扣分", "比例", "是否", "何时", "期限",
            )
        )
        if policy_intent and ("推荐政策" in chunk.source or "接收政策" in chunk.source):
            score += 0.22
        if policy_intent and "录取名单" in chunk.source:
            score -= 0.45
        return score

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        dot = sum(a * b for a, b in zip(left, right, strict=False))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        query_embedding: list[float] | None = None,
        one_per_source: bool = False,
    ) -> list[RetrievalHit]:
        raw_bm25 = score_query(query, self.bm25)
        normalized_bm25 = minmax_normalize(raw_bm25)
        query_tokens = set(tokenize(query))
        embedding_scores = [0.0] * len(self.chunks)
        has_embeddings = bool(query_embedding and self.embeddings)
        if has_embeddings:
            embedding_raw = [
                self._cosine(query_embedding or [], vector) for vector in self.embeddings or []
            ]
            embedding_scores = minmax_normalize(embedding_raw)

        hits: list[RetrievalHit] = []
        for index, chunk in enumerate(self.chunks):
            heuristic = self._heuristic(query, chunk, query_tokens)
            if has_embeddings:
                score = (
                    0.50 * normalized_bm25[index]
                    + 0.30 * embedding_scores[index]
                    + heuristic
                )
            else:
                score = normalized_bm25[index] + heuristic
            if raw_bm25[index] <= 0 and heuristic <= 0:
                continue
            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    score=score,
                    bm25_score=raw_bm25[index],
                    embedding_score=embedding_scores[index],
                    heuristic_score=heuristic,
                )
            )
        hits.sort(key=lambda hit: hit.score, reverse=True)
        if not one_per_source:
            return hits[:top_k]

        selected: list[RetrievalHit] = []
        seen_sources: set[str] = set()
        for hit in hits:
            if hit.chunk.source in seen_sources:
                continue
            selected.append(hit)
            seen_sources.add(hit.chunk.source)
            if len(selected) >= top_k:
                break
        return selected


def citation_locator(hit: RetrievalHit) -> str:
    chunk = hit.chunk
    parts: list[str] = []
    for value in (chunk.school, chunk.college, chunk.title):
        value = re.sub(r"\s+", " ", value).strip(" ·，,")
        if value and value not in parts:
            parts.append(value)

    location = ""
    if chunk.page_number is not None:
        page_end = chunk.page_end_number or chunk.page_number
        location = (
            f"第{chunk.page_number}页"
            if page_end == chunk.page_number
            else f"第{chunk.page_number}-{page_end}页"
        )
    if chunk.heading:
        heading = re.sub(r"\s+", " ", chunk.heading).strip()
        if heading and heading != chunk.title:
            location = f"{location} · {heading[:80]}" if location else heading[:80]
    if not location:
        location = f"第{chunk.parent_index + 1}节"
    parts.append(location)

    filename = PurePosixPath(chunk.source.replace("\\", "/")).name
    if not filename:
        filename = chunk.source
    parts.append(f"（源文件：{filename}）")
    return " · ".join(parts)

