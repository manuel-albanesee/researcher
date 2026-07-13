"""
Claim <-> citation verification — the flagship differentiator identified in
the product review: no mainstream "deep research" tool checks that a
citation actually supports the claim it's attached to, only that the URL
resolves. This module does the former.

Granularity is deliberately coarse (paragraph, not sentence): splitting
citation-laden academic prose into sentences is fragile, and paragraph-level
checks already catch the failure mode that matters in practice — a citation
dropped in as decoration rather than actually backing what's said.

This costs one extra LLM call per (paragraph, citation) pair, so it's
opt-in (`enable_claim_verification`, `--verify-claims`) rather than
always-on like the free, URL-only citation validation in
`researcher.citations`.
"""
from __future__ import annotations

import json
import logging
import re

from researcher.cache import Cache, cache_key
from researcher.citations import extract_citations
from researcher.llm import LLMClient
from researcher.sources.semantic_scholar import build_ss_paper_lookup_id, resolve_paper_ss

log = logging.getLogger(__name__)

_VERIFY_SYSTEM = {
    "it": """Sei un revisore scientifico rigoroso. Ricevi un'affermazione tratta da un testo e l'abstract del paper citato a supporto.
Valuta se l'abstract supporta EFFETTIVAMENTE l'affermazione.

Rispondi SOLO con un oggetto JSON (nessun testo aggiuntivo):
{"verdict": "supported", "reason": "una frase breve"}

Il campo "verdict" deve essere uno tra:
- "supported": l'abstract conferma chiaramente quanto affermato
- "partial": l'abstract è pertinente ma non conferma tutti i dettagli
- "unsupported": l'abstract non ha relazione con l'affermazione, o la contraddice""",
    "en": """You are a rigorous scientific reviewer. You receive a claim from a text and the abstract of the paper cited to support it.
Assess whether the abstract ACTUALLY supports the claim.

Respond ONLY with a JSON object (no extra text):
{"verdict": "supported", "reason": "one short sentence"}

The "verdict" field must be one of:
- "supported": the abstract clearly confirms what is claimed
- "partial": the abstract is relevant but doesn't confirm every detail
- "unsupported": the abstract is unrelated to the claim, or contradicts it""",
}

_CITATION_INLINE = re.compile(r'\[([^\]]+)\]\((https?://[^\)]+)\)')

_BADGE = {"supported": " [OK]", "partial": " [~]", "unsupported": " [!]", "unknown": ""}


def _split_into_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def _strip_citation_markup(paragraph: str) -> str:
    """Replaces [Author, Year](url) with 'Author, Year' so the LLM reads prose, not markdown."""
    return _CITATION_INLINE.sub(r'\1', paragraph)


def _resolve_abstract(url: str, cache: Cache, api_key_ss: str) -> str:
    lookup_id = build_ss_paper_lookup_id(url)
    if not lookup_id:
        return ""
    data = resolve_paper_ss(url, cache, api_key_ss)
    return (data or {}).get("abstract") or ""


def _ask_llm(client: LLMClient, claim_text: str, abstract: str, lang: str, max_tokens: int) -> dict:
    prompt = (
        f"AFFERMAZIONE:\n{claim_text}\n\n"
        f"ABSTRACT DEL PAPER CITATO:\n{abstract[:800]}\n\n"
        "Valuta il supporto."
    )
    system = _VERIFY_SYSTEM.get(lang) or _VERIFY_SYSTEM["en"]
    try:
        raw = client.chat(system=system, user=prompt, max_tokens=max_tokens).strip()
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if not match:
            return {"verdict": "unknown", "reason": "Risposta LLM non parsabile."}
        data = json.loads(match.group())
        if data.get("verdict") not in ("supported", "partial", "unsupported"):
            data["verdict"] = "unknown"
        return data
    except Exception as e:
        log.debug(f"  Claim verification LLM fallita: {e}")
        return {"verdict": "unknown", "reason": str(e)}


def verify_claims(
    synthesis_text: str,
    client: LLMClient,
    cache: Cache,
    *,
    lang: str = "en",
    semantic_scholar_api_key: str = "",
    max_tokens: int = 150,
) -> list[dict]:
    """
    Scans every paragraph containing a citation and checks the cited paper's
    abstract against the paragraph's claim. Returns a list of
    {paragraph_excerpt, url, display, verdict, reason}, one entry per
    (paragraph, citation) pair.
    """
    results: list[dict] = []
    for paragraph in _split_into_paragraphs(synthesis_text):
        citations = extract_citations(paragraph)
        if not citations:
            continue
        claim_text = _strip_citation_markup(paragraph)

        for c in citations:
            abstract = _resolve_abstract(c["url"], cache, semantic_scholar_api_key)
            if not abstract:
                results.append({
                    "paragraph_excerpt": claim_text[:200], "url": c["url"], "display": c["display_text"],
                    "verdict": "unknown", "reason": "Abstract non disponibile per la verifica.",
                })
                continue

            cache_k = cache_key("claim_verify", claim_text, abstract)
            cached = cache.get(cache_k, ttl_days=0)
            if cached:
                verdict_data = json.loads(cached)
            else:
                verdict_data = _ask_llm(client, claim_text, abstract, lang, max_tokens)
                cache.set(cache_k, json.dumps(verdict_data))

            results.append({
                "paragraph_excerpt": claim_text[:200],
                "url": c["url"],
                "display": c["display_text"],
                "verdict": verdict_data.get("verdict", "unknown"),
                "reason": verdict_data.get("reason", ""),
            })

    log.info(f"  Claim verification: {len(results)} coppie claim/citazione controllate")
    return results


def verification_summary_md(results: list[dict]) -> str:
    """Markdown block summarizing claim verification results, appended to synthesis.md."""
    if not results:
        return ""
    counts = {"supported": 0, "partial": 0, "unsupported": 0, "unknown": 0}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    total = len(results)
    pct_supported = round(100 * counts["supported"] / total) if total else 0

    lines = [
        "\n\n---\n\n## Report Verifica Claim <-> Citazione\n",
        f"**{pct_supported}%** delle {total} coppie claim/citazione risultano pienamente supportate "
        f"dall'abstract del paper citato "
        f"({counts['supported']} supported, {counts['partial']} partial, "
        f"{counts['unsupported']} unsupported, {counts['unknown']} non verificabili).\n",
    ]
    flagged = [r for r in results if r["verdict"] in ("partial", "unsupported")]
    if flagged:
        lines.append("**Coppie da rivedere:**\n")
        for r in flagged:
            tag = "PARTIAL" if r["verdict"] == "partial" else "UNSUPPORTED"
            lines.append(f"- `[{tag}]` {r['display']} — {r['reason']}")
    return "\n".join(lines)


def inject_verification_badges(synthesis_text: str, results: list[dict]) -> str:
    """
    Inserts an inline badge right after each citation whose paragraph was
    checked: [OK] supported, [~] partial, [!] unsupported. Assumes citations
    are encountered in the same left-to-right, top-to-bottom order they were
    checked in (true for a single verify_claims() pass over the same text).
    """
    if not results:
        return synthesis_text

    badges_by_url: dict[str, list[str]] = {}
    for r in results:
        badge = _BADGE.get(r["verdict"], "")
        if badge:
            badges_by_url.setdefault(r["url"], []).append(badge)

    def _replacer(match: re.Match) -> str:
        display, url = match.group(1), match.group(2)
        queue = badges_by_url.get(url)
        badge = queue.pop(0) if queue else ""
        return f"[{display}]({url}){badge}"

    return _CITATION_INLINE.sub(_replacer, synthesis_text)
