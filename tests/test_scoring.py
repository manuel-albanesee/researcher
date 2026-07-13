"""Unit tests for researcher.scoring — pure functions, no network/model I/O.

The real sentence-transformers model is swapped for a deterministic fake via
monkeypatching `_embedding_model`, so these tests run fast and offline.
"""
from __future__ import annotations

import torch

from researcher import scoring
from tests.conftest import make_paper


class _FakeEmbeddingModel:
    """Deterministic stand-in for SentenceTransformer — no download, no GPU/CPU inference."""

    def encode(self, texts, convert_to_tensor=True, show_progress_bar=False):
        single = isinstance(texts, str)
        items = [texts] if single else texts
        vectors = [[abs(hash(t)) % 997 / 997.0, len(t) / 200.0, 1.0] for t in items]
        tensor = torch.tensor(vectors, dtype=torch.float32)
        return tensor[0] if single else tensor


def _patch_embeddings(monkeypatch):
    monkeypatch.setattr(scoring, "_embedding_model", lambda name: _FakeEmbeddingModel())


def test_deduplicate_prefers_doi_and_highest_citations():
    papers = [
        make_paper(title="Same Paper", doi="10.1/x", citations=5),
        make_paper(title="Same Paper", doi="10.1/x", citations=50),  # duplicate DOI, more citations
    ]
    result = scoring.deduplicate(papers)
    assert len(result) == 1
    assert result[0]["citations"] == 50


def test_deduplicate_falls_back_to_arxiv_id():
    # Same arXiv id, different titles/citations (e.g. two sources disagreeing
    # on the exact title string) -> still deduped by id, keeping the max citations.
    papers = [
        make_paper(title="A", doi="", url="https://arxiv.org/abs/2301.00001", citations=1),
        make_paper(title="A different title", doi="", url="https://arxiv.org/abs/2301.00001", citations=9),
    ]
    result = scoring.deduplicate(papers)
    assert len(result) == 1
    assert result[0]["citations"] == 9


def test_deduplicate_keeps_distinct_arxiv_versions_separate():
    # Versioned arXiv ids (v1/v2) are not collapsed by the current id-based
    # dedup — documents the existing behavior rather than asserting it's ideal.
    papers = [
        make_paper(title="A", doi="", url="https://arxiv.org/abs/2301.00001", citations=1),
        make_paper(title="A", doi="", url="https://arxiv.org/abs/2301.00001v2", citations=9),
    ]
    result = scoring.deduplicate(papers)
    assert len(result) == 2


def test_deduplicate_falls_back_to_normalized_title():
    papers = [
        make_paper(title="Deep Learning: A Survey", doi="", url="", citations=1),
        make_paper(title="deep learning a survey", doi="", url="", citations=2),
    ]
    result = scoring.deduplicate(papers)
    assert len(result) == 1


def test_filter_by_year_zero_disables_filter():
    papers = [make_paper(year=1990), make_paper(year=2024)]
    assert scoring.filter_by_year(papers, 0) == papers


def test_filter_by_year_drops_older_and_missing_year():
    papers = [make_paper(year=2010), make_paper(year=2023), make_paper(year=None)]
    result = scoring.filter_by_year(papers, 2020)
    assert len(result) == 1
    assert result[0]["year"] == 2023


def test_score_papers_adds_score_and_sorts_descending(monkeypatch):
    _patch_embeddings(monkeypatch)
    papers = [
        make_paper(title="Low citations", citations=1, year=2015),
        make_paper(title="High citations", citations=1000, year=2024),
    ]
    result = scoring.score_papers(
        papers, "test topic",
        embedding_model_name="fake", weight_citations=0.4, weight_recency=0.2, weight_semantic=0.4,
    )
    assert all("score" in p and "score_detail" in p for p in result)
    assert result[0]["score"] >= result[1]["score"]


def test_score_papers_empty_list_returns_empty(monkeypatch):
    _patch_embeddings(monkeypatch)
    assert scoring.score_papers([], "topic", embedding_model_name="fake",
                                 weight_citations=0.4, weight_recency=0.2, weight_semantic=0.4) == []


def test_mmr_select_returns_k_papers(monkeypatch):
    _patch_embeddings(monkeypatch)
    papers = [make_paper(title=f"Paper {i}", citations=i) for i in range(10)]
    for i, p in enumerate(papers):
        p["score"] = float(i)
    result = scoring.mmr_select(papers, k=3, lambda_mmr=0.6, embedding_model_name="fake")
    assert len(result) == 3


def test_mmr_select_noop_when_fewer_papers_than_k(monkeypatch):
    _patch_embeddings(monkeypatch)
    papers = [make_paper(title="Only one")]
    result = scoring.mmr_select(papers, k=5, embedding_model_name="fake")
    assert result == papers
