from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from .text import tokenize


@dataclass(slots=True)
class PreparedBM25:
    document_terms: list[dict[str, int]]
    document_lengths: list[int]
    document_frequency: dict[str, int]
    average_length: float
    total_documents: int


def prepare_documents(texts: Iterable[str], k1: float = 1.5, b: float = 0.75) -> PreparedBM25:
    """Build a compact BM25 state. k1/b are retained here for API clarity."""
    del k1, b
    document_terms: list[dict[str, int]] = []
    document_lengths: list[int] = []
    document_frequency: Counter[str] = Counter()
    for text in texts:
        counts = Counter(tokenize(text))
        document_terms.append(dict(counts))
        length = sum(counts.values())
        document_lengths.append(length)
        document_frequency.update(counts.keys())
    total = len(document_terms)
    average = sum(document_lengths) / total if total else 0.0
    return PreparedBM25(
        document_terms=document_terms,
        document_lengths=document_lengths,
        document_frequency=dict(document_frequency),
        average_length=average,
        total_documents=total,
    )


def score_query(
    query: str,
    prepared: PreparedBM25,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    terms = list(dict.fromkeys(tokenize(query)))
    documents = prepared.total_documents
    if not terms or not documents:
        return [0.0] * documents
    average = prepared.average_length or 1.0
    scores = [0.0] * documents
    for term in terms:
        frequency = prepared.document_frequency.get(term, 0)
        if not frequency:
            continue
        idf = math.log(1.0 + (documents - frequency + 0.5) / (frequency + 0.5))
        for index, counts in enumerate(prepared.document_terms):
            term_frequency = counts.get(term, 0)
            if not term_frequency:
                continue
            length_norm = k1 * (1.0 - b + b * prepared.document_lengths[index] / average)
            scores[index] += idf * (
                term_frequency * (k1 + 1.0) / (term_frequency + length_norm)
            )
    return scores


def minmax_normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if math.isclose(low, high):
        return [1.0 if high > 0 else 0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]

