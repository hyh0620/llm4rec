from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class QueryIntent:
    raw_text: str
    positive_topics: list[str]
    negative_topics: list[str]
    positive_styles: list[str]
    negative_styles: list[str]


@dataclass(frozen=True)
class CandidateItem:
    content_id: str
    query_score: float
    profile_score: float
    sources: tuple[str, ...]


def unique_preserve_order(values: Iterable[str]) -> list[str]:
    ordered: list[str] = []
    for value in values:
        if value not in ordered:
            ordered.append(value)
    return ordered

