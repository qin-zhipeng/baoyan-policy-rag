from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Settings
from .generation import AnswerResult, answer_question, faithfulness_lexical
from .llm import LLMError, chat_completion, parse_json_object
from .retrieval import Retriever, citation_locator


@dataclass(slots=True)
class GoldenItem:
    id: str
    question: str
    expected_files: list[str]
    must_contain: list[str]
    answerable: bool = True
    category: str = "uncategorized"


def load_golden(path: Path) -> list[GoldenItem]:
    items: list[GoldenItem] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            try:
                items.append(
                    GoldenItem(
                        id=str(value["id"]),
                        question=value["question"],
                        expected_files=list(value.get("expected_files", [])),
                        must_contain=list(value.get("must_contain", [])),
                        answerable=bool(value.get("answerable", True)),
                        category=str(value.get("category", "uncategorized")),
                    )
                )
            except KeyError as exc:
                raise ValueError(f"golden line {line_number} is missing {exc}") from exc
    return items


def _file_matches(actual: str, expected: str) -> bool:
    return actual == expected or actual.endswith(expected) or expected.endswith(actual)


def _retrieval_files(hits: list[Any], limit: int = 5) -> list[str]:
    files: list[str] = []
    for hit in hits:
        source = hit.chunk.source
        if source not in files:
            files.append(source)
        if len(files) >= limit:
            break
    return files


def _rank_for_expected(ranked_files: list[str], expected_files: list[str]) -> int | None:
    if not expected_files:
        return None
    covered: list[str] = []
    for rank, actual in enumerate(ranked_files, start=1):
        if any(_file_matches(actual, expected) for expected in expected_files):
            covered.append(actual)
        if all(
            any(_file_matches(actual_file, expected) for actual_file in covered)
            for expected in expected_files
        ):
            return rank
    return None


def _is_refusal(answer: str) -> bool:
    normalized = re.sub(r"\s+", "", answer)
    markers = ("无法从当前政策库中确认", "材料不足", "无法确认", "未找到")
    return any(marker in normalized for marker in markers)


def _citation_indexes(answer: str) -> list[int]:
    return sorted(
        {
            int(value)
            for value in re.findall(r"\[(\d+)\]", answer)
            if int(value) >= 1
        }
    )


def _keypoint_coverage(item: GoldenItem, answer: str) -> float:
    if not item.answerable:
        return 1.0 if _is_refusal(answer) else 0.0
    if not item.must_contain:
        return 1.0
    normalized_answer = re.sub(r"\s+", "", unicodedata.normalize("NFKC", answer)).lower()
    matched = sum(
        re.sub(r"\s+", "", unicodedata.normalize("NFKC", point)).lower()
        in normalized_answer
        for point in item.must_contain
    )
    return matched / len(item.must_contain)


def _cited_hits(result: AnswerResult) -> list[Any]:
    return [
        result.hits[index - 1]
        for index in _citation_indexes(result.answer)
        if index <= len(result.hits)
    ]


def _has_readable_locator(hit: Any) -> bool:
    locator = citation_locator(hit)
    chunk = hit.chunk
    if "章节：正文" in locator or "（源文件：" not in locator:
        return False
    if locator.count(" · ") < 2:
        return False
    if chunk.school and chunk.school not in locator:
        return False
    if chunk.college and chunk.college not in locator:
        return False
    has_page = bool(re.search(r"第\d+(?:-\d+)?(?:页|节)", locator))
    has_heading = bool(chunk.heading and chunk.heading[:40] in locator)
    return has_page or has_heading


def _citation_correct(item: GoldenItem, result: AnswerResult) -> bool:
    if not item.answerable:
        return _is_refusal(result.answer)
    cited_hits = _cited_hits(result)
    if not cited_hits:
        return False
    cited_sources = [hit.chunk.source for hit in cited_hits]
    if not all(
        any(_file_matches(actual, expected) for actual in cited_sources)
        for expected in item.expected_files
    ):
        return False
    return all(_has_readable_locator(hit) for hit in cited_hits)


def _judge_faithfulness(
    settings: Settings,
    records: list[dict[str, Any]],
) -> dict[str, float]:
    scores: dict[str, float] = {}
    batch_size = 5
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        prompt_items = []
        for record in batch:
            prompt_items.append(
                {
                    "id": record["id"],
                    "question": record["question"],
                    "answer": record["answer"][:1800],
                    "evidence": record["evidence"][:3500],
                    "answerable": record["answerable"],
                }
            )
        raw = chat_completion(
            settings,
            [
                {
                    "role": "system",
                    "content": (
                        "你是 RAG 忠实度裁判。判断答案是否只被证据支持，且没有编造具体事实。"
                        "若 answerable=false 且答案明确拒答，必须记 1；"
                        "若 answerable=true 但答案被无依据拒答，记 0。"
                        "只返回 JSON：{\"scores\":{\"题号\":0或1}}。"
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(prompt_items, ensure_ascii=False),
                },
            ],
            max_tokens=500,
        )
        values = parse_json_object(raw).get("scores", {})
        for record in batch:
            try:
                scores[record["id"]] = 1.0 if float(values[record["id"]]) >= 0.5 else 0.0
            except (KeyError, TypeError, ValueError):
                scores[record["id"]] = record["lexical_faithfulness"]
    return scores


def _markdown_report(
    metrics: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    dataset_name: str,
    llm_available: bool,
    llm_model: str,
) -> str:
    lines = [
        f"# 保研政策 RAG 评测报告：{dataset_name}",
        "",
        "## 汇总",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 题目数 | {metrics['questions']} |",
        f"| 可回答题数 | {metrics['answerable_questions']} |",
        f"| 全源 Recall@5 | {metrics['recall_at_5']:.4f} |",
        f"| 全源 MRR | {metrics['mrr']:.4f} |",
        f"| 引用准确率 | {metrics['citation_accuracy']:.4f} |",
        f"| 拒答准确率 | {metrics['refusal_accuracy']:.4f} |",
        f"| 答案要点覆盖率 | {metrics['keypoint_recall']:.4f} |",
        f"| 答案要点全命中率 | {metrics['answer_accuracy']:.4f} |",
        f"| 忠实度 | {metrics['faithfulness']:.4f} |",
        "",
    ]
    if dataset_name == "golden_test":
        lines.extend(
            [
                "`test` 集与真实语料分离构造，题目为人工编写，不照抄原文。",
                "",
            ]
        )
    judge = (
        f"LLM（OpenAI 兼容接口；当前模型：`{llm_model}`）"
        if llm_available
        else "词面覆盖（无可用 LLM）"
    )
    lines.extend(
        [
            f"忠实度裁判：{judge}。",
            "",
            "## 分类结果",
            "",
            "| 类别 | 题数 | 全源 Recall@5 | 答案要点覆盖率 | 引用准确率 | 拒答准确率 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for category, values in metrics["categories"].items():
        lines.append(
            f"| {category} | {values['questions']} | {values['recall_at_5']:.4f} | "
            f"{values['keypoint_recall']:.4f} | {values['citation_accuracy']:.4f} | "
            f"{values['refusal_accuracy']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 逐题结果",
            "",
            "| 题号 | 类别 | 可回答 | 全源 Recall@5 | 全源齐备排名 | 要点覆盖 | 引用命中 | 拒答判断 | 忠实度 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['id']} | {row['category']} | {'是' if row['answerable'] else '否'} | "
            f"{row['recall_at_5']:.0f} | {row['rank'] or '-'} | "
            f"{row['keypoint_coverage']:.2f} | {row['citation_correct']:.0f} | "
            f"{row['refusal_correct']:.0f} | "
            f"{row['faithfulness']:.2f} |"
        )
    lines.extend(["", "## 问题与答案", ""])
    for row in rows:
        lines.extend(
            [
                f"### {row['id']}",
                "",
                f"**问题：** {row['question']}",
                "",
                f"**答案：** {row['answer']}",
                "",
                f"**Top 5 文件：** {'；'.join(row['top_files']) if row['top_files'] else '无'}",
                "",
            ]
        )
    return "\n".join(lines)


def _category_metrics(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for category in sorted({row["category"] for row in rows}):
        subset = [row for row in rows if row["category"] == category]
        answerable = [row for row in subset if row["answerable"]]
        result[category] = {
            "questions": len(subset),
            "recall_at_5": (
                sum(row["recall_at_5"] for row in answerable) / len(answerable)
                if answerable
                else 0.0
            ),
            "keypoint_recall": (
                sum(row["keypoint_coverage"] for row in answerable) / len(answerable)
                if answerable
                else 0.0
            ),
            "citation_accuracy": sum(row["citation_correct"] for row in subset) / len(subset),
            "refusal_accuracy": sum(row["refusal_correct"] for row in subset) / len(subset),
        }
    return result


def evaluate(
    settings: Settings,
    golden_path: Path,
    report_path: Path,
    *,
    use_llm: bool = True,
) -> dict[str, Any]:
    items = load_golden(golden_path)
    retriever = Retriever.load(settings.index_dir)
    rows: list[dict[str, Any]] = []
    judge_records: list[dict[str, Any]] = []
    for item in items:
        retrieval_hits = retriever.search(item.question, top_k=30)
        ranked_files = _retrieval_files(retrieval_hits, limit=5)
        rank = _rank_for_expected(ranked_files, item.expected_files)
        result = answer_question(
            item.question,
            retriever,
            settings,
            top_k=8,
            use_llm=use_llm,
        )
        citation_correct = _citation_correct(item, result)
        refused = _is_refusal(result.answer)
        refusal_correct = refused if not item.answerable else not refused
        keypoint_coverage = _keypoint_coverage(item, result.answer)
        evidence = "\n".join(hit.chunk.text for hit in result.hits)
        lexical = (
            faithfulness_lexical(result.answer, evidence)
            if item.answerable
            else (1.0 if refusal_correct else 0.0)
        )
        row = {
            "id": item.id,
            "category": item.category,
            "question": item.question,
            "answerable": item.answerable,
            "answer": result.answer,
            "mode": result.mode,
            "top_files": ranked_files,
            "rank": rank,
            "recall_at_5": 1.0 if rank else 0.0,
            "keypoint_coverage": keypoint_coverage,
            "answer_correct": 1.0 if keypoint_coverage == 1.0 else 0.0,
            "citation_correct": 1.0 if citation_correct else 0.0,
            "refusal_correct": 1.0 if refusal_correct else 0.0,
            "lexical_faithfulness": lexical,
            "faithfulness": lexical,
            "warnings": result.warnings,
        }
        rows.append(row)
        judge_records.append(
            {
                "id": item.id,
                "question": item.question,
                "answer": result.answer,
                "evidence": evidence,
                "answerable": item.answerable,
                "lexical_faithfulness": lexical,
            }
        )

    llm_available = bool(
        use_llm
        and settings.llm_api_key
        and any(row["mode"] == "llm" for row in rows)
    )
    if llm_available:
        try:
            judged = _judge_faithfulness(settings, judge_records)
            for row in rows:
                if not row["answerable"] and row["refusal_correct"]:
                    row["faithfulness"] = 1.0
                else:
                    row["faithfulness"] = judged.get(
                        row["id"], row["lexical_faithfulness"]
                    )
        except (LLMError, ValueError):
            llm_available = False

    answerable_rows = [row for row in rows if row["answerable"]]
    metrics = {
        "questions": len(rows),
        "answerable_questions": len(answerable_rows),
        "recall_at_5": (
            sum(row["recall_at_5"] for row in answerable_rows) / len(answerable_rows)
            if answerable_rows
            else 0.0
        ),
        "mrr": (
            sum(1.0 / row["rank"] for row in answerable_rows if row["rank"])
            + sum(0.0 for row in answerable_rows if not row["rank"])
        )
        / len(answerable_rows)
        if answerable_rows
        else 0.0,
        "keypoint_recall": (
            sum(row["keypoint_coverage"] for row in answerable_rows) / len(answerable_rows)
            if answerable_rows
            else 0.0
        ),
        "answer_accuracy": (
            sum(row["answer_correct"] for row in answerable_rows) / len(answerable_rows)
            if answerable_rows
            else 0.0
        ),
        "citation_accuracy": sum(row["citation_correct"] for row in rows) / len(rows)
        if rows
        else 0.0,
        "refusal_accuracy": sum(row["refusal_correct"] for row in rows) / len(rows)
        if rows
        else 0.0,
        "faithfulness": sum(row["faithfulness"] for row in rows) / len(rows)
        if rows
        else 0.0,
        "faithfulness_judge": "llm" if llm_available else "lexical",
        "categories": _category_metrics(rows),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        _markdown_report(
            metrics,
            rows,
            dataset_name=golden_path.stem,
            llm_available=llm_available,
            llm_model=settings.llm_model,
        ),
        encoding="utf-8",
    )
    return {
        "metrics": metrics,
        "rows": rows,
        "report": str(report_path),
        "dataset": golden_path.stem,
    }
