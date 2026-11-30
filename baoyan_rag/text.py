from __future__ import annotations

import re
import unicodedata
from functools import lru_cache


_TOKEN_RE = re.compile(r"[A-Za-z]+(?:[+#.-][A-Za-z0-9]+)*|\d+(?:\.\d+)?%?|[\u3400-\u9fff]+")
_YEAR_RE = re.compile(r"(?:19|20)\d{2}")

STOPWORDS = {
    "的", "了", "和", "与", "及", "或", "在", "是", "为", "对", "从", "按",
    "中", "内", "有", "无", "请问", "什么", "多少", "如何", "是否", "哪些",
    "怎么", "怎么算", "以及", "一个", "可以", "需要", "规定", "要求", "文件",
    "政策", "保研", "推免", "研究生",
}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\u3000]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def cjk_bigrams(text: str) -> list[str]:
    grams: list[str] = []
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        if len(run) == 1:
            grams.append(run)
        else:
            grams.extend(run[index : index + 2] for index in range(len(run) - 1))
    return grams


@lru_cache(maxsize=1)
def _jieba_available() -> bool:
    try:
        import jieba  # noqa: F401
    except ImportError:
        return False
    import logging

    jieba.setLogLevel(logging.ERROR)
    return True


def tokenize(text: str) -> list[str]:
    text = normalize_text(text).lower()
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        value = match.group(0)
        if re.fullmatch(r"[\u3400-\u9fff]+", value):
            if _jieba_available():
                import jieba

                tokens.extend(piece.strip() for piece in jieba.cut_for_search(value) if piece.strip())
            else:
                tokens.extend(cjk_bigrams(value))
        else:
            tokens.append(value)
    return [token for token in tokens if token not in STOPWORDS and len(token) > 0]


def tokenize_cached(text: str) -> list[str]:
    return tokenize(text)


def query_terms(text: str) -> list[str]:
    terms = tokenize(text)
    return list(dict.fromkeys(terms))


def extract_years(text: str) -> list[str]:
    return sorted(set(_YEAR_RE.findall(text)))


def lexical_coverage(answer: str, evidence: str) -> float:
    answer_terms = set(token for token in query_terms(answer) if len(token) >= 2)
    if not answer_terms:
        return 0.0
    evidence_terms = set(query_terms(evidence))
    return len(answer_terms & evidence_terms) / len(answer_terms)


def first_meaningful_line(text: str, fallback: str) -> str:
    for line in text.splitlines():
        line = line.strip(" #\t")
        if len(line) >= 2:
            return line[:120]
    return fallback

