"""Unit tests for researcher.expansion — parsing and text-manipulation helpers."""
from __future__ import annotations

from researcher.expansion import (
    _apply_diff_to_content,
    _strip_code_fences,
    _strip_leading_heading,
    collect_all_cited_urls,
    parse_synthesis,
)


def test_strip_code_fences_removes_markdown_wrapper():
    text = "```markdown\nSome content here.\n```"
    assert _strip_code_fences(text) == "Some content here."


def test_strip_code_fences_noop_without_wrapper():
    text = "Plain content."
    assert _strip_code_fences(text) == "Plain content."


def test_strip_leading_heading_removes_consecutive_headings():
    text = "## Title\n### Subtitle\nActual content starts here."
    assert _strip_leading_heading(text) == "Actual content starts here."


def test_strip_leading_heading_noop_without_heading():
    text = "Actual content starts here."
    assert _strip_leading_heading(text) == "Actual content starts here."


def test_parse_synthesis_splits_on_h2_headers(tmp_path):
    md = (
        "# Macro Topic\n\n"
        "*Run ID: 123*\n\n"
        "---\n\n"
        "## First Section\n\nContent of first section.\n\n"
        "## Second Section\n\nContent of second section.\n"
    )
    path = tmp_path / "synthesis.md"
    path.write_text(md, encoding="utf-8")

    sections = parse_synthesis(path)
    assert len(sections) == 2
    assert sections[0]["title"] == "First Section"
    assert "Content of first section" in sections[0]["content"]
    assert sections[1]["title"] == "Second Section"


def test_collect_all_cited_urls():
    sections = [
        {"content": "Claim [A, 2020](https://doi.org/10.1/a)."},
        {"content": "Another [B, 2021](https://doi.org/10.1/b)."},
    ]
    urls = collect_all_cited_urls(sections)
    assert urls == {"https://doi.org/10.1/a", "https://doi.org/10.1/b"}


def test_apply_diff_inserts_after_correct_paragraph():
    original = "First paragraph.\n\nSecond paragraph."
    diff = (
        "[INSERISCI_DOPO_PARAGRAFO_1]\n"
        "New paragraph after the first.\n"
    )
    result = _apply_diff_to_content(original, diff)
    paragraphs = [p.strip() for p in result.split("\n\n") if p.strip()]
    assert paragraphs == ["First paragraph.", "New paragraph after the first.", "Second paragraph."]


def test_apply_diff_inserts_at_end():
    original = "Only paragraph."
    diff = "[INSERISCI_ALLA_FINE]\nAppended paragraph.\n"
    result = _apply_diff_to_content(original, diff)
    assert result.strip().endswith("Appended paragraph.")


def test_apply_diff_falls_back_to_append_when_unrecognized():
    original = "Original text."
    diff = "Just some free text without markers."
    result = _apply_diff_to_content(original, diff)
    assert "Original text." in result
    assert "Just some free text without markers." in result
