from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from baoyan_rag.bm25 import prepare_documents
from baoyan_rag.chunking import MAX_CHARS, MIN_CHARS, make_child_chunks
from baoyan_rag.config import PROJECT_ROOT, Settings
from baoyan_rag.evaluation import GoldenItem, _keypoint_coverage, _rank_for_expected
from baoyan_rag.generation import answer_question, format_answer
from baoyan_rag.index_store import build_index, file_sha256
from baoyan_rag.models import ChildChunk, ParsedDocument, RetrievalHit, Section
from baoyan_rag.parsing import parse_file
from baoyan_rag.retrieval import Retriever, _school_alias_candidates, citation_locator
from serve import create_server


@pytest.fixture()
def synthetic_index(tmp_path: Path) -> tuple[Retriever, dict]:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    examples = PROJECT_ROOT / "examples"
    for name in ("policy_a.md", "policy_b.docx", "policy_c.pdf", "policy_d.html"):
        shutil.copy2(examples / name, corpus / name)
    settings = Settings.from_env(corpus_dir=corpus, index_dir=tmp_path / "index")
    settings.embeddings_enabled = False
    report = build_index(settings, force=True, build_embeddings=False)
    return Retriever.load(settings.index_dir), report


@pytest.fixture()
def web_server(tmp_path: Path):
    corpus = tmp_path / "web-corpus"
    corpus.mkdir()
    examples = PROJECT_ROOT / "examples"
    for name in ("policy_a.md", "policy_b.docx", "policy_c.pdf", "policy_d.html"):
        shutil.copy2(examples / name, corpus / name)
    settings = Settings.from_env(corpus_dir=corpus, index_dir=tmp_path / "web-index")
    settings.llm_api_key = ""  # unit tests must not call a live model
    build_index(settings, force=True, build_embeddings=False)

    server = create_server(settings.index_dir, port=0, settings=settings)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_ingest_parses_all_four_synthetic_formats(
    synthetic_index: tuple[Retriever, dict],
) -> None:
    _, report = synthetic_index
    assert report["files_discovered"] == 4
    assert report["files_indexed"] == 4
    assert report["files_without_usable_text"] == 0
    assert report["files_hard_failed"] == 0
    assert report["extension_counts"] == {"docx": 1, "html": 1, "md": 1, "pdf": 1}
    assert report["children"] >= 4
    assert report["children_over_700_chars"] == 0


def test_html_parser_extracts_title_table_and_cohort_year(
    synthetic_index: tuple[Retriever, dict],
) -> None:
    retriever, _ = synthetic_index
    hits = retriever.search("云岭大学计算机学院综合考核加分项目有哪些？", top_k=5)
    html_hits = [hit for hit in hits if hit.chunk.source.endswith("policy_d.html")]
    assert html_hits
    chunk = html_hits[0].chunk
    assert "省级学科竞赛一等奖 | 0.30分" in chunk.text
    assert chunk.title == "云岭大学计算机学院2027年推免综合考核计分细则"
    assert chunk.school == "云岭大学"
    assert "2027" in chunk.year_terms
    assert "2026" not in chunk.year_terms


def test_bm25_plus_heuristic_retrieval(synthetic_index: tuple[Retriever, dict]) -> None:
    retriever, _ = synthetic_index
    hits = retriever.search("云岭大学英语六级和绩点要求是什么？", top_k=3)
    assert hits
    assert hits[0].chunk.source.endswith("policy_b.docx")
    assert any("425" in hit.chunk.text and "3.20" in hit.chunk.text for hit in hits)


def test_school_alias_generation_does_not_expand_city_to_bare_name() -> None:
    nanjing_aliases = _school_alias_candidates("南京大学")
    nannong_aliases = _school_alias_candidates("南京农业大学")

    assert "南京" not in nanjing_aliases
    assert {"南农", "南农大"} <= nannong_aliases


def _retrieval_chunk(chunk_id: str, school: str, text: str) -> ChildChunk:
    return ChildChunk(
        id=chunk_id,
        doc_id=f"doc-{chunk_id}",
        source=f"推荐政策/{school}/校级/{chunk_id}.md",
        title=f"{school}推免政策",
        text=text,
        parent_index=0,
        chunk_index=0,
        heading="",
        page_number=None,
        section_type="section",
        school=school,
        year_terms=["2027"],
        college="校级",
        policy_type="推荐政策",
    )


def test_west_jiaotong_alias_prefers_xian_jiaotong() -> None:
    chunks = [
        _retrieval_chunk("xian", "西安交通大学", "西安交通大学推免政策与申请条件。"),
        _retrieval_chunk("southwest", "西南交通大学", "西南交通大学推免政策与申请条件。"),
    ]
    retriever = Retriever(chunks, prepare_documents(chunk.text for chunk in chunks))

    hits = retriever.search("西交的推免政策", top_k=2)

    assert hits
    assert hits[0].chunk.school == "西安交通大学"


def test_multi_school_results_follow_question_order() -> None:
    chunks = [
        _retrieval_chunk("xian-a", "西安交通大学", "西安交通大学公共管理推免材料。"),
        _retrieval_chunk("xian-b", "西安交通大学", "西安交通大学推免申请材料。"),
        _retrieval_chunk("southwest", "西南交通大学", "西南交通大学公共管理推免材料。"),
    ]
    retriever = Retriever(chunks, prepare_documents(chunk.text for chunk in chunks))

    hits = retriever.search(
        "西南交通大学和西安交通大学的公共管理推免材料差在哪？",
        top_k=3,
    )

    schools = [hit.chunk.school for hit in hits]
    assert schools[0] == "西南交通大学"
    assert schools.index("西南交通大学") < schools.index("西安交通大学")


def test_offline_answer_has_citation_and_table_text(
    synthetic_index: tuple[Retriever, dict],
) -> None:
    retriever, _ = synthetic_index
    settings = Settings.from_env(index_dir=PROJECT_ROOT / "index")
    result = answer_question(
        "国际组织实习满3个月加多少分？",
        retriever,
        settings,
        top_k=3,
        use_llm=False,
    )
    assert result.mode == "extractive"
    assert "[1]" in result.answer
    assert "章节：正文" not in "\n".join(result.citations)
    assert any("国际组织实习满3个月 | 0.50分" in hit.chunk.text for hit in result.hits)


def test_min_score_filters_after_top_k(
    synthetic_index: tuple[Retriever, dict],
) -> None:
    retriever, _ = synthetic_index
    settings = Settings.from_env(index_dir=PROJECT_ROOT / "index")
    result = answer_question(
        "云岭大学英语六级和绩点要求是什么？",
        retriever,
        settings,
        top_k=3,
        min_score=0.0,
        use_llm=False,
    )
    assert result.hits
    assert result.hits[0].chunk.source.endswith("policy_b.docx")
    assert result.hits[0].score >= 0
    assert "425" in result.answer


def test_all_filtered_hits_returns_corpus_refusal(
    synthetic_index: tuple[Retriever, dict],
) -> None:
    retriever, _ = synthetic_index
    settings = Settings.from_env(index_dir=PROJECT_ROOT / "index")
    result = answer_question(
        "火星基地的招生名额是多少？",
        retriever,
        settings,
        top_k=3,
        min_score=100.0,
        use_llm=False,
    )
    assert result.hits == []
    assert result.citations == []
    assert result.answer == "在现有语料中没有找到与“火星基地的招生名额是多少？”直接相关的依据。"
    assert "引用来源：" not in format_answer(result)


def test_chunk_packing_keeps_document_chunks_in_range() -> None:
    paragraphs = [
        f"第{index}段：" + ("申请人须如实提交材料并参加学院综合考核。" * 9)
        for index in range(1, 10)
    ]
    document = ParsedDocument(
        source="推荐政策/测试大学/测试学院/附件/政策.md",
        title="测试大学测试学院2027年推免实施细则",
        extension="md",
        file_hash="test",
        parser="markdown",
        sections=[Section(text="\n\n".join(paragraphs), heading="申请条件")],
        school="测试大学",
        college="测试学院",
        policy_type="推荐政策",
    )
    chunks = make_child_chunks(document, "a" * 64)
    lengths = [len(chunk.text) for chunk in chunks]
    assert len(chunks) >= 3
    assert all(MIN_CHARS <= length <= MAX_CHARS for length in lengths)
    assert sum(length < MIN_CHARS for length in lengths) / len(lengths) < 0.10


def test_readable_citation_uses_school_college_title_and_page(tmp_path: Path) -> None:
    source = "推荐政策/云岭大学/计算机学院/附件/附件_5ba8ae97.pdf"
    target = tmp_path / "policy.pdf"
    shutil.copy2(PROJECT_ROOT / "examples" / "policy_c.pdf", target)
    document = parse_file(target, source, file_sha256(target))
    chunks = make_child_chunks(document, "b" * 64)
    locator = citation_locator(RetrievalHit(chunk=chunks[0], score=1.0))
    assert document.school == "云岭大学"
    assert document.college == "计算机学院"
    assert "云岭大学 · 计算机学院 · " in locator
    assert "第1页" in locator
    assert "（源文件：附件_5ba8ae97.pdf）" in locator
    assert "章节：正文" not in locator


def test_multi_source_rank_requires_every_expected_file() -> None:
    assert _rank_for_expected(["A", "B", "C"], ["A", "B"]) == 2
    assert _rank_for_expected(["A", "C", "B"], ["A", "B"]) == 3
    assert _rank_for_expected(["A", "C"], ["A", "B"]) is None


def test_title_year_conflict_uses_filename_year(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "测试大学2025年推免实施细则.md").write_text(
        "# 测试大学2024年推免实施细则\n\n申请人须参加学院综合考核。",
        encoding="utf-8",
    )
    settings = Settings.from_env(corpus_dir=corpus, index_dir=tmp_path / "index")
    report = build_index(settings, force=True, build_embeddings=False)

    assert len(report["title_year_conflicts"]) == 1
    conflict = report["title_year_conflicts"][0]
    assert conflict["title_before"] == "测试大学2024年推免实施细则"
    assert conflict["title_after"] == "测试大学2025年推免实施细则"
    assert conflict["filename_year"] == "2025"
    assert conflict["title_years"] == ["2024"]


def test_answer_keypoint_coverage_requires_each_expected_fact() -> None:
    item = GoldenItem(
        id="test",
        question="两所学校的权重分别是多少？",
        expected_files=[],
        must_contain=["0.65", "0.35", "80%"],
    )
    assert _keypoint_coverage(item, "权重分别为 0.65 和 0.35。") == pytest.approx(2 / 3)
    assert _keypoint_coverage(item, "权重为 0.65、0.35 和 80%。") == 1.0


def test_local_web_meta_returns_index_summary(web_server: str) -> None:
    with urlopen(f"{web_server}/api/meta", timeout=5) as response:
        assert response.status == 200
        payload = json.loads(response.read().decode("utf-8"))
    assert payload["chunks"] >= 4
    assert payload["files"] == 4
    assert "云岭大学" in payload["schools"]
    assert "2027" in payload["years"]


def test_local_web_ask_without_key_uses_extractive_mode(web_server: str) -> None:
    request = Request(
        f"{web_server}/api/ask",
        data=json.dumps(
            {
                "question": "云岭大学英语六级和绩点要求是什么？",
                "key": "",
                "school": None,
                "year": None,
                "top_k": 6,
            },
            ensure_ascii=False,
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=10) as response:
        assert response.status == 200
        payload = json.loads(response.read().decode("utf-8"))
    assert payload["mode"] == "extractive"
    assert payload["answer"].startswith("原文片段模式：")
    assert payload["refused"] is False
    assert payload["citations"]


def test_local_web_ask_refuses_school_missing_from_index(web_server: str) -> None:
    request = Request(
        f"{web_server}/api/ask",
        data=json.dumps(
            {
                "question": "东北林业大学的加分政策是什么？",
                "key": "",
                "school": None,
                "year": None,
                "top_k": 6,
            },
            ensure_ascii=False,
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=10) as response:
        assert response.status == 200
        payload = json.loads(response.read().decode("utf-8"))
    assert payload["refused"] is True
    assert "当前语料未收录东北林业大学" in payload["answer"]
    assert "库内共 3 所院校" in payload["answer"]
    assert payload["citations"] == []


def test_local_web_doc_endpoint_serves_source_and_rejects_traversal(
    web_server: str,
) -> None:
    with urlopen(f"{web_server}/api/doc?source=policy_d.html", timeout=5) as response:
        assert response.status == 200
        assert "云岭大学" in response.read().decode("utf-8")
    with pytest.raises(HTTPError) as exc:
        urlopen(f"{web_server}/api/doc?source=..%2F..%2Fsecret.txt", timeout=5)
    assert exc.value.code == 404


def test_local_web_ask_hard_filters_recognized_school(web_server: str) -> None:
    request = Request(
        f"{web_server}/api/ask",
        data=json.dumps(
            {
                "question": "云岭大学英语六级和绩点要求是什么？",
                "key": "",
                "school": None,
                "year": None,
                "top_k": 6,
            },
            ensure_ascii=False,
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=10) as response:
        assert response.status == 200
        payload = json.loads(response.read().decode("utf-8"))
    assert payload["refused"] is False
    assert payload["citations"]
    assert {citation["school"] for citation in payload["citations"]} == {"云岭大学"}

