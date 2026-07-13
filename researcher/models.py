"""Shared data model for retrieved papers."""
from __future__ import annotations

from typing import Optional, TypedDict


class Paper(TypedDict):
    source: str
    title: str
    authors: list[str]
    year: Optional[int]
    abstract: str
    url: str
    doi: str
    citations: int
    subtopic_id: str
    concepts: list[str]       # academic keywords (from OpenAlex)
    affiliations: list[str]   # author institutions (from OpenAlex)


def normalize_paper(source: str, data: dict) -> Paper:
    """Common schema for every paper regardless of source."""
    return {
        "source": source,
        "title": (data.get("title") or "").strip(),
        "authors": data.get("authors") or [],
        "year": data.get("year"),
        "abstract": (data.get("abstract") or "").strip(),
        "url": data.get("url") or "",
        "doi": data.get("doi") or "",
        "citations": data.get("citations") or 0,
        "subtopic_id": data.get("subtopic_id") or "",
        "concepts": data.get("concepts") or [],
        "affiliations": data.get("affiliations") or [],
    }
