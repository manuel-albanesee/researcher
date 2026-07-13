"""Unit tests for researcher.export — BibTeX and DOCX generation."""
from __future__ import annotations

import pytest

from researcher.export import _dedupe_key, _guess_bibtex_key, to_bibtex, to_docx


def test_guess_bibtex_key_extracts_author_and_year():
    assert _guess_bibtex_key("Smith et al., 2020") == "smith2020"


def test_guess_bibtex_key_falls_back_when_unparseable():
    assert _guess_bibtex_key("2020") == "ref2020"


def test_dedupe_key_appends_suffix_on_collision():
    seen: set[str] = set()
    assert _dedupe_key("smith2020", seen) == "smith2020"
    assert _dedupe_key("smith2020", seen) == "smith2020a"
    assert _dedupe_key("smith2020", seen) == "smith2020b"


def test_to_bibtex_uses_paper_metadata_when_available():
    synthesis = "Some claim [Smith et al., 2020](https://doi.org/10.1/x)."
    papers = [{
        "url": "https://doi.org/10.1/x", "title": "A Great Paper",
        "authors": ["Smith, J.", "Doe, A."], "year": 2020, "doi": "10.1/x",
    }]
    bib = to_bibtex(synthesis, papers)
    assert "@article{smith2020," in bib
    assert "author = {Smith, J. and Doe, A.}" in bib
    assert "title = {A Great Paper}" in bib
    assert "doi = {10.1/x}" in bib


def test_to_bibtex_falls_back_to_misc_without_paper_metadata():
    synthesis = "Some claim [Jones, 2019](https://doi.org/10.1/y)."
    bib = to_bibtex(synthesis, papers=None)
    assert "@misc{jones2019," in bib
    assert "note = {Jones, 2019}" in bib


def test_to_bibtex_dedupes_same_author_year_across_different_papers():
    synthesis = (
        "First claim [Smith, 2020](https://doi.org/10.1/a). "
        "Second claim [Smith, 2020](https://doi.org/10.1/b)."
    )
    bib = to_bibtex(synthesis, papers=None)
    assert "@misc{smith2020," in bib
    assert "@misc{smith2020a," in bib


def test_to_bibtex_empty_synthesis_returns_empty_string():
    assert to_bibtex("No citations here at all.", []) == ""


def test_to_docx_creates_readable_document(tmp_path):
    docx = pytest.importorskip("docx")  # skip cleanly if python-docx isn't installed

    synthesis = (
        "# Macro Topic\n\n"
        "## Section One\n\n"
        "Some claim [Author, 2020](https://doi.org/10.1/x) with **bold** text.\n\n"
        "> A blockquote note.\n"
    )
    out_path = tmp_path / "synthesis.docx"
    result = to_docx(synthesis, out_path, title="Macro Topic")

    assert result == out_path
    assert out_path.exists()

    doc = docx.Document(str(out_path))
    all_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Section One" in all_text
    assert "Author, 2020 (https://doi.org/10.1/x)" in all_text
    assert "bold" in all_text
    assert "A blockquote note." in all_text
