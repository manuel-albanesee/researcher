"""Unit tests for researcher.citations."""
from __future__ import annotations

from researcher.citations import citation_validation_md, extract_citations


def test_extract_citations_finds_all_and_dedupes():
    text = (
        "Some claim [Smith et al., 2020](https://doi.org/10.1/a). "
        "Another claim [Jones, 2021](https://arxiv.org/abs/2101.00001). "
        "Repeated [Smith et al., 2020](https://doi.org/10.1/a)."
    )
    result = extract_citations(text)
    assert len(result) == 2
    urls = {c["url"] for c in result}
    assert urls == {"https://doi.org/10.1/a", "https://arxiv.org/abs/2101.00001"}


def test_extract_citations_strips_trailing_punctuation():
    text = "See [Author, 2022](https://doi.org/10.1/x)."
    result = extract_citations(text)
    assert result[0]["url"] == "https://doi.org/10.1/x"


def test_extract_citations_empty_text():
    assert extract_citations("") == []


def test_citation_validation_md_all_verified():
    results = [{"url": "u1", "display": "d1", "status": "verified", "resolved_title": "T"}]
    md = citation_validation_md(results)
    assert "1 citazioni sono state verificate" in md


def test_citation_validation_md_reports_bad():
    results = [
        {"url": "u1", "display": "d1", "status": "verified", "resolved_title": "T"},
        {"url": "u2", "display": "d2", "status": "unreachable", "resolved_title": None},
    ]
    md = citation_validation_md(results)
    assert "1/2 citazioni non risolte" in md
    assert "u2" in md


def test_citation_validation_md_empty_results():
    assert citation_validation_md([]) == ""
