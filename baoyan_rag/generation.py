from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import Settings
from .llm import LLMError, chat_completion, embedding_requests, parse_json_object
from .models import RetrievalHit
from .retrieval import Retriever, citation_locator
from .text import lexical_coverage, query_terms


REFUSAL_TEXT = "无法从当前政策库中确认。"


@dataclass(slots=True)
class AnswerResult:
    question: str
    answer: str
    hits: list[RetrievalHit]
    mode: str
    warnings: list[str] = field(default_factory=list)

    @property
    def citations(self) -> list[str]:
        return [citation_locator(hit) for hit in self.hits]


def _focused_lines(question: str, text: str, limit: int = 3) -> list[str]:
    term_list = [term for term in query_terms(question) if len(term) >= 2]
    terms = set(term_list)
    adjacent_phrases = {
        left + right
        for left, right in zip(term_list, term_list[1:])
        if len(left + right) >= 3 and left + right in question
    }
    ranked: list[tuple[int, int, str]] = []
    for index, raw_line in enumerate(text.splitlines()):
        line = raw_line.strip()
        if len(line) < 3:
            continue
        overlap = sum(len(term) for term in terms if term in line)
        overlap += sum(len(phrase) for phrase in adjacent_phrases if phrase in line)
        if overlap:
            ranked.append((overlap, index, line[:260]))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [line for _, _, line in ranked[:limit]]


def _contexts(question: str, hits: list[RetrievalHit], char_limit: int = 9000) -> str:
    blocks: list[str] = []
    used = 0
    hit_lines: list[tuple[int, str, list[str]]] = []
    for index, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        location = citation_locator(hit)
        focused = _focused_lines(question, chunk.text)
        year_label = chunk.year_terms[0] if chunk.year_terms else ""
        hit_lines.append((index, year_label, focused))
        focus_block = "\n".join(f"命中行：{line}" for line in focused)
        block = f"[{index}] 来源：{location}\n{focus_block}\n原文：{chunk.text.strip()}"
        if used + len(block) > char_limit:
            break
        blocks.append(block)
        used += len(block)
    overview = [
        f"[{index}]" + (f"[{year_label}] " if year_label else " ") + line
        for index, year_label, lines in hit_lines
        for line in lines
    ][:24]
    if overview:
        blocks.insert(0, "重点命中行：\n" + "\n".join(overview))
    return "\n\n".join(blocks)


def _query_embedding(settings: Settings, question: str) -> list[float] | None:
    if not settings.embeddings_enabled or not settings.embedding_model:
        return None
    try:
        return embedding_requests(settings, [question])[0]
    except LLMError:
        return None


def _evidence_is_missing_requested_property(
    question: str,
    hits: list[RetrievalHit],
) -> bool:
    """Use conservative lexical probes when no model is available."""
    evidence = "\n".join(
        " ".join(
            (
                hit.chunk.text,
                hit.chunk.title,
                hit.chunk.school,
                hit.chunk.college,
                hit.chunk.source,
            )
        )
        for hit in hits[:6]
    )
    probe_groups = (
        ("联系方式", "联系人", "电话", "邮箱", "评委", "面试官"),
        ("落户", "户口", "户籍"),
        ("宿舍", "住宿", "住宿费", "学费", "收费", "收费标准"),
    )
    return any(
        any(probe in question for probe in group)
        and not any(probe in evidence for probe in group)
        for group in probe_groups
    )


def _extractive(question: str, hits: list[RetrievalHit]) -> str:
    if not hits:
        return REFUSAL_TEXT
    if _evidence_is_missing_requested_property(question, hits):
        return REFUSAL_TEXT
    terms = set(query_terms(question))
    numeric_intent = any(
        marker in question
        for marker in (
            "多少", "金额", "上限", "比例", "系数", "名额", "分值", "几分",
            "扣多少", "加多少", "期限", "日期", "时间", "何时",
        )
    )
    currency_intent = any(
        marker in question for marker in ("金额", "资助", "奖励", "补贴", "经费")
    )
    candidates: list[tuple[float, str, int]] = []
    for index, hit in enumerate(hits[:6], start=1):
        text = re.sub(r"\s+", " ", hit.chunk.text)
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[。！？；;])", text)
            if len(sentence.strip()) >= 8
        ]
        for sentence in sentences:
            if len(sentence) > 260:
                sentence = sentence[:260].rstrip() + "…"
            overlap = len(terms & set(query_terms(sentence)))
            if overlap:
                coverage = overlap / max(len(terms), 1)
                numeric_bonus = 0.0
                if numeric_intent:
                    has_number = bool(re.search(r"\d", sentence))
                    numeric_bonus = 2.0 if has_number else -1.0
                if currency_intent:
                    has_money = bool(
                        re.search(r"(?:人民币|[¥￥]\s*\d|\d+(?:\.\d+)?\s*(?:万)?元)", sentence)
                    )
                    numeric_bonus = 4.0 if has_money else (0.2 if re.search(r"\d", sentence) else -1.0)
                score = coverage * 2.5 + min(overlap, 5) * 0.2
                score += hit.score * 0.05 + numeric_bonus
                candidates.append((score, sentence, index))
    if not candidates:
        return REFUSAL_TEXT
    candidates.sort(reverse=True)
    chosen: list[tuple[str, int]] = []
    seen: set[str] = set()
    multi_source_intent = any(
        marker in question
        for marker in (
            "分别",
            "和",
            "与",
            "各",
            "相较",
            "差异",
            "变化",
            "哪一年",
            "2024",
            "2025",
            "哪些",
        )
    )
    if multi_source_intent:
        seen_sources: set[int] = set()
        for _, sentence, source_index in candidates:
            if sentence in seen or source_index in seen_sources:
                continue
            chosen.append((sentence, source_index))
            seen.add(sentence)
            seen_sources.add(source_index)
            if len(chosen) == 4:
                break
    else:
        for _, sentence, source_index in candidates:
            if sentence in seen:
                continue
            chosen.append((sentence, source_index))
            seen.add(sentence)
            if len(chosen) == 3:
                break
    if not chosen:
        return REFUSAL_TEXT
    return "\n".join(f"- {sentence} [{index}]" for sentence, index in chosen)


def _ensure_citation(answer: str, hits: list[RetrievalHit]) -> str:
    if not hits or REFUSAL_TEXT in answer:
        return answer

    def replace(match: re.Match[str]) -> str:
        index = int(match.group(1))
        return f"[{index}]" if 1 <= index <= len(hits) else "[1]"

    normalized = re.sub(r"\[(\d+)\]", replace, answer)
    if re.search(r"\[\d+\]", normalized):
        return normalized
    return f"{normalized.rstrip()} [1]"


def answer_question(
    question: str,
    retriever: Retriever,
    settings: Settings,
    *,
    top_k: int = 8,
    min_score: float = 0.0,
    use_llm: bool = True,
    rerank: bool = False,
) -> AnswerResult:
    warnings: list[str] = []
    query_vector = _query_embedding(settings, question)
    if settings.embeddings_enabled and query_vector is None:
        warnings.append("embedding query failed; using BM25 and heuristics")
    hits = retriever.search(
        question,
        top_k=max(top_k, 10) if rerank else top_k,
        query_embedding=query_vector,
        one_per_source=rerank,
    )

    if rerank and hits:
        if use_llm and settings.llm_api_key:
            listing = "\n".join(
                f"{index}. {hit.chunk.source} | {hit.chunk.heading or hit.chunk.page_number or ''}"
                for index, hit in enumerate(hits, start=1)
            )
            try:
                raw = chat_completion(
                    settings,
                    [
                        {
                            "role": "system",
                            "content": "你是检索重排器。只返回 JSON：{\"order\":[整数,...]}。",
                        },
                        {
                            "role": "user",
                            "content": f"问题：{question}\n候选：\n{listing}",
                        },
                    ],
                    max_tokens=300,
                )
                order = parse_json_object(raw).get("order", [])
                reordered = [
                    hits[index - 1]
                    for index in order
                    if isinstance(index, int) and 1 <= index <= len(hits)
                ]
                reordered.extend(hit for hit in hits if hit not in reordered)
                hits = reordered[:top_k]
            except (LLMError, ValueError):
                warnings.append("LLM rerank failed; kept heuristic order")
        else:
            warnings.append("LLM unavailable; rerank used heuristic order")
    hits = hits[:top_k]
    hits = [hit for hit in hits if hit.score >= min_score]

    if not hits:
        return AnswerResult(
            question=question,
            answer=f"在现有语料中没有找到与“{question}”直接相关的依据。",
            hits=[],
            mode="extractive",
            warnings=warnings,
        )

    if use_llm and settings.llm_api_key and hits:
        context = _contexts(question, hits)
        messages = [
            {
                "role": "system",
                "content": (
                    "你是严谨的保研政策问答助手。只依据给定材料回答，不得补充材料外事实。"
                    "先逐项核对问题中的每个子问题和比较对象，分别给出对应来源的答案；"
                    "比较题不得只回答其中一方。每个事实句末尾必须用 [1]、[2] 这样的编号引用来源。"
                    "表格按相邻行列读取，保留原文数字、单位和限定语，不得因排版换行判定信息缺失。"
                    "表格中的专业/项目名称与其同一行或相邻行出现的数字属于同一条记录；"
                    "专业名称和数字被 PDF 换行拆开时仍应关联，不得因此拒答。"
                    "问某项上限、总上限、权重或总名额时，优先找带“上限、最多、不超过、累计满、总、占”等"
                    "限定词的总量表述，不要用下级明细代替被问的总量。"
                    "同一名称在两个年份分别出现数值时，先分别列出各年份数值，再按问题计算差额或变化；"
                    "招生目录调整本身不构成拒答理由。"
                    "两个值都在材料中时，可以进行比较和简单差值计算，不得因问题要求比较或计算而拒答。"
                    "材料只写「参照××办法执行」而没有给出本院具体数值时，按原文说明这一情况并引用来源，"
                    "不得编造数值，也不要简单拒答。"
                    f"所有相关材料都确实没有该信息时只回答：{REFUSAL_TEXT}"
                ),
            },
            {
                "role": "user",
                "content": f"问题：{question}\n\n材料：\n{context}",
            },
        ]
        try:
            answer = chat_completion(settings, messages, max_tokens=900)
            return AnswerResult(
                question=question,
                answer=_ensure_citation(answer.strip(), hits),
                hits=hits,
                mode="llm",
                warnings=warnings,
            )
        except LLMError as exc:
            warnings.append(f"LLM generation failed; extractive fallback: {exc}")

    answer = _extractive(question, hits)
    return AnswerResult(
        question=question,
        answer=answer,
        hits=hits,
        mode="extractive",
        warnings=warnings,
    )


def format_answer(result: AnswerResult) -> str:
    lines = [
        f"问题：{result.question}",
        f"模式：{result.mode}",
        "",
        "答案：",
        result.answer,
    ]
    if result.hits:
        lines.extend(["", "引用来源："])
        for index, hit in enumerate(result.hits, start=1):
            lines.append(
                f"[{index}] {citation_locator(hit)} | 得分 {hit.score:.4f} | "
                f"BM25 {hit.bm25_score:.4f} | 启发式 {hit.heuristic_score:.4f}"
            )
    if result.warnings:
        lines.extend(["", "运行提示："])
        lines.extend(f"- {warning}" for warning in result.warnings)
    return "\n".join(lines)


def faithfulness_lexical(answer: str, evidence: str) -> float:
    return lexical_coverage(answer, evidence)

