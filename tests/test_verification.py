"""Unit tests for researcher.verification — the claim<->citation checker.

Network calls (SS resolution) and LLM calls are mocked; only the SQLite
cache is real (backed by a tmp_path file), which is cheap and offline.
"""
from __future__ import annotations

from researcher import verification
from researcher.cache import Cache


class _FakeLLMClient:
    def __init__(self, verdicts):
        self._verdicts = list(verdicts)

    def chat(self, *, system, user, max_tokens, temperature=0):
        import json
        return json.dumps(self._verdicts.pop(0))


def _patch_abstract(monkeypatch, abstract_by_url: dict):
    def _fake_resolve(url, cache, api_key_ss=""):
        return {"abstract": abstract_by_url.get(url, "")} if url in abstract_by_url else None

    monkeypatch.setattr(verification, "resolve_paper_ss", _fake_resolve)
    monkeypatch.setattr(verification, "build_ss_paper_lookup_id", lambda url: url if url in abstract_by_url else None)


def test_strip_citation_markup_keeps_display_text():
    text = "LLMs improve learning [Smith et al., 2020](https://doi.org/10.1/a)."
    assert verification._strip_citation_markup(text) == "LLMs improve learning Smith et al., 2020."


def test_split_into_paragraphs():
    text = "First paragraph.\n\nSecond paragraph.\n\n\nThird."
    assert verification._split_into_paragraphs(text) == ["First paragraph.", "Second paragraph.", "Third."]


def test_verify_claims_supported_verdict(tmp_path, monkeypatch):
    cache = Cache(str(tmp_path / "cache.db"))
    url = "https://doi.org/10.1/supported"
    _patch_abstract(monkeypatch, {url: "This paper shows X improves Y significantly."})

    synthesis = f"X clearly improves Y [Author, 2021]({url})."
    client = _FakeLLMClient([{"verdict": "supported", "reason": "Matches directly."}])

    results = verification.verify_claims(synthesis, client, cache, lang="en")
    assert len(results) == 1
    assert results[0]["verdict"] == "supported"
    assert results[0]["url"] == url


def test_verify_claims_unknown_when_abstract_missing(tmp_path, monkeypatch):
    cache = Cache(str(tmp_path / "cache.db"))
    _patch_abstract(monkeypatch, {})  # no abstract resolvable for any url

    synthesis = "Some claim [Author, 2021](https://doi.org/10.1/missing)."
    client = _FakeLLMClient([])  # should never be called

    results = verification.verify_claims(synthesis, client, cache, lang="en")
    assert results[0]["verdict"] == "unknown"


def test_verify_claims_uses_cache_on_second_call(tmp_path, monkeypatch):
    cache = Cache(str(tmp_path / "cache.db"))
    url = "https://doi.org/10.1/cached"
    _patch_abstract(monkeypatch, {url: "Same abstract every time."})
    synthesis = f"Same claim text [Author, 2021]({url})."

    client = _FakeLLMClient([{"verdict": "supported", "reason": "ok"}])
    verification.verify_claims(synthesis, client, cache, lang="en")

    # Second call: LLM has no more canned responses queued -> would raise
    # IndexError if invoked again, proving the cached verdict was reused.
    results = verification.verify_claims(synthesis, client, cache, lang="en")
    assert results[0]["verdict"] == "supported"


def test_verify_claims_skips_paragraphs_without_citations(tmp_path, monkeypatch):
    cache = Cache(str(tmp_path / "cache.db"))
    _patch_abstract(monkeypatch, {})
    synthesis = "Just a plain paragraph with no citation at all."
    results = verification.verify_claims(synthesis, _FakeLLMClient([]), cache, lang="en")
    assert results == []


def test_verification_summary_md_reports_percentage():
    results = [
        {"url": "u1", "display": "A", "verdict": "supported", "reason": ""},
        {"url": "u2", "display": "B", "verdict": "unsupported", "reason": "No relation."},
    ]
    md = verification.verification_summary_md(results)
    assert "50%" in md
    assert "UNSUPPORTED" in md
    assert "No relation." in md


def test_verification_summary_md_empty():
    assert verification.verification_summary_md([]) == ""


def test_inject_verification_badges_adds_ok_and_warning_tags():
    text = "Claim one [A, 2020](https://u1). Claim two [B, 2021](https://u2)."
    results = [
        {"url": "https://u1", "display": "A, 2020", "verdict": "supported", "reason": ""},
        {"url": "https://u2", "display": "B, 2021", "verdict": "unsupported", "reason": ""},
    ]
    result = verification.inject_verification_badges(text, results)
    assert "[A, 2020](https://u1) [OK]" in result
    assert "[B, 2021](https://u2) [!]" in result


def test_inject_verification_badges_noop_without_results():
    text = "Untouched [A, 2020](https://u1)."
    assert verification.inject_verification_badges(text, []) == text
