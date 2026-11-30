from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from .models import ChildChunk, ParsedDocument, Section
from .text import extract_years, normalize_text


MIN_CHARS = 400
TARGET_CHARS = 560
MAX_CHARS = 700


def infer_school(source: str) -> str:
    parts = [part for part in PurePosixPath(source).parts if part]
    for index, part in enumerate(parts[:-1]):
        if part in {"推荐政策", "接收政策", "历年补充"} and index + 1 < len(parts):
            candidate = parts[index + 1]
            if candidate.endswith(("大学", "学院", "学校", "研究院")):
                return candidate
    for part in parts[:-1]:
        if part.endswith(("大学", "学院", "学校", "研究院")):
            return part
    return ""


def _split_chars(text: str) -> list[str]:
    text = normalize_text(text)
    if len(text) <= MAX_CHARS:
        return [text] if text else []
    break_chars = set("\n。；;！？!?")
    chunks: list[str] = []
    start = 0
    size = len(text)
    while start < size:
        remaining = size - start
        if remaining <= MAX_CHARS:
            chunks.append(text[start:].strip())
            break
        target_end = min(size, start + TARGET_CHARS)
        hard_end = min(size, start + MAX_CHARS)
        lower = min(start + MIN_CHARS, hard_end)
        candidates = [
            index + 1
            for index in range(max(start, target_end - 140), hard_end)
            if text[index] in break_chars
        ]
        candidates = [end for end in candidates if end >= lower]
        end = candidates[-1] if candidates else hard_end
        if end >= size:
            chunks.append(text[start:].strip())
            break
        chunks.append(text[start:end].strip())
        start = end
    return [chunk for chunk in chunks if chunk]


@dataclass(slots=True)
class _TextUnit:
    text: str
    parent_index: int
    heading: str
    page_number: int | None
    section_type: str


def _document_units(document: ParsedDocument) -> list[_TextUnit]:
    units: list[_TextUnit] = []
    for parent_index, section in enumerate(document.sections):
        text = normalize_text(section.text)
        if not text:
            continue
        if section.heading and not text.startswith(section.heading):
            text = f"{section.heading}\n{text}"
        paragraphs = [
            normalize_text(part)
            for part in re.split(r"\n\s*\n", text)
            if normalize_text(part)
        ]
        for paragraph in paragraphs or [text]:
            for piece in _split_chars(paragraph):
                units.append(
                    _TextUnit(
                        text=piece,
                        parent_index=parent_index,
                        heading=section.heading,
                        page_number=section.page_number,
                        section_type=section.kind,
                    )
                )
    return units


def _unit_length(units: list[_TextUnit]) -> int:
    return sum(len(unit.text) for unit in units) + max(0, len(units) - 1)


def _split_unit(unit: _TextUnit, cut: int) -> tuple[_TextUnit, _TextUnit]:
    head = _TextUnit(
        text=unit.text[:cut].strip(),
        parent_index=unit.parent_index,
        heading=unit.heading,
        page_number=unit.page_number,
        section_type=unit.section_type,
    )
    tail = _TextUnit(
        text=unit.text[cut:].strip(),
        parent_index=unit.parent_index,
        heading=unit.heading,
        page_number=unit.page_number,
        section_type=unit.section_type,
    )
    return head, tail


def _boundary_cut(text: str, minimum: int, preferred: int) -> int:
    minimum = max(1, min(minimum, len(text) - 1))
    preferred = max(minimum, min(preferred, len(text) - 1))
    upper = min(len(text) - 1, preferred + 80)
    candidates = [
        index
        for index in range(max(minimum - 20, 0), upper)
        if text[index] in set("\n。；;！？!?")
    ]
    if candidates:
        return min(candidates, key=lambda index: abs((index + 1) - preferred)) + 1
    return preferred


def _group_units(units: list[_TextUnit]) -> list[list[_TextUnit]]:
    groups: list[list[_TextUnit]] = []
    current: list[_TextUnit] = []
    for unit in units:
        if current and _unit_length(current) >= TARGET_CHARS:
            groups.append(current)
            current = []
        candidate_length = _unit_length(current + [unit])
        if current and candidate_length > MAX_CHARS:
            current_length = _unit_length(current)
            if current_length < MIN_CHARS:
                minimum = MIN_CHARS - current_length
                preferred = TARGET_CHARS - current_length - 1
                available = MAX_CHARS - current_length - 1
                if minimum <= available:
                    preferred = min(preferred, available)
                    cut = _boundary_cut(unit.text, minimum, preferred)
                    head, tail = _split_unit(unit, cut)
                    if head.text and tail.text:
                        current.append(head)
                        groups.append(current)
                        current = [tail]
                        continue
            groups.append(current)
            current = []
        current.append(unit)
    if current:
        groups.append(current)

    if len(groups) >= 2 and _unit_length(groups[-1]) < MIN_CHARS:
        if _unit_length(groups[-2] + groups[-1]) <= MAX_CHARS:
            groups[-2].extend(groups.pop())
        else:
            short = groups[-1]
            previous = groups[-2]
            while (
                _unit_length(short) < MIN_CHARS
                and previous
                and len(previous) > 1
            ):
                previous_length = _unit_length(previous)
                needed = MIN_CHARS - _unit_length(short)
                max_short = MAX_CHARS - _unit_length(short) - 1
                max_previous = previous_length - MIN_CHARS - 1
                movable = min(max_short, max_previous, len(previous[-1].text))
                if movable < needed:
                    break
                head, tail = _split_unit(
                    previous[-1],
                    len(previous[-1].text) - movable,
                )
                if not head.text or not tail.text:
                    previous.pop()
                    short.insert(0, tail or head)
                    continue
                previous[-1] = head
                short.insert(0, tail)
    return groups


def make_child_chunks(document: ParsedDocument, doc_id: str) -> list[ChildChunk]:
    school = document.school or infer_school(document.source)
    if document.extension in {"html", "htm"}:
        # HTML filenames end with a publication date (2026-09-14) while the
        # title carries the policy cohort (2027届). Prefer the cohort year.
        year_terms = extract_years(document.title) or extract_years(document.source)
    else:
        year_terms = extract_years(document.source + "\n" + document.title)
    chunks: list[ChildChunk] = []
    for chunk_index, group in enumerate(_group_units(_document_units(document))):
        start = group[0]
        end = group[-1]
        section_types = {unit.section_type for unit in group}
        chunks.append(
            ChildChunk(
                id=f"{doc_id[:16]}-{chunk_index:05d}",
                doc_id=doc_id,
                source=document.source,
                title=document.title,
                text="\n".join(unit.text for unit in group),
                parent_index=start.parent_index,
                chunk_index=chunk_index,
                heading=start.heading,
                page_number=start.page_number,
                section_type=(
                    section_types.pop()
                    if len(section_types) == 1
                    else "mixed"
                ),
                school=school,
                year_terms=year_terms,
                college=document.college,
                policy_type=document.policy_type,
                page_end_number=end.page_number,
            )
        )
    return chunks


def parent_label(section: Section) -> str:
    if section.heading:
        return section.heading
    if section.page_number is not None:
        return f"第{section.page_number}页"
    return "正文"
