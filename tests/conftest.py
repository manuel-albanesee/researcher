"""Shared pytest fixtures."""
from __future__ import annotations

import pytest

from researcher.models import normalize_paper


def make_paper(**overrides) -> dict:
    base = {
        "source": "arxiv",
        "title": "A Paper About Testing",
        "authors": ["A. Author"],
        "year": 2022,
        "abstract": "This paper is about testing things.",
        "url": "https://arxiv.org/abs/2201.00001",
        "doi": "",
        "citations": 10,
        "subtopic_id": "S1",
    }
    base.update(overrides)
    return normalize_paper(base["source"], base)


@pytest.fixture
def sample_papers() -> list[dict]:
    return [
        make_paper(title="Paper One", url="https://arxiv.org/abs/2201.00001", citations=100, year=2023),
        make_paper(title="Paper Two", url="https://arxiv.org/abs/2201.00002", citations=5, year=2016),
        make_paper(
            title="Paper Three", doi="10.1234/abc", url="https://doi.org/10.1234/abc",
            citations=0, year=2024,
        ),
    ]
