from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Section:
    text: str
    heading: str = ""
    heading_level: int = 0
    page_number: int | None = None
    kind: str = "section"

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Section":
        return cls(**value)


@dataclass(slots=True)
class ParsedDocument:
    source: str
    title: str
    extension: str
    file_hash: str
    parser: str
    sections: list[Section] = field(default_factory=list)
    empty_pages: int = 0
    warnings: list[str] = field(default_factory=list)
    school: str = ""
    college: str = ""
    policy_type: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["sections"] = [asdict(section) for section in self.sections]
        return data

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ParsedDocument":
        data = dict(value)
        data["sections"] = [Section.from_dict(item) for item in data.get("sections", [])]
        data.setdefault("school", "")
        data.setdefault("college", "")
        data.setdefault("policy_type", "")
        return cls(**data)


@dataclass(slots=True)
class ChildChunk:
    id: str
    doc_id: str
    source: str
    title: str
    text: str
    parent_index: int
    chunk_index: int
    heading: str
    page_number: int | None
    section_type: str
    school: str
    year_terms: list[str]
    college: str = ""
    policy_type: str = ""
    page_end_number: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ChildChunk":
        data = dict(value)
        data.setdefault("college", "")
        data.setdefault("policy_type", "")
        data.setdefault("page_end_number", None)
        return cls(**data)


@dataclass(slots=True)
class RetrievalHit:
    chunk: ChildChunk
    score: float
    bm25_score: float = 0.0
    embedding_score: float = 0.0
    heuristic_score: float = 0.0

