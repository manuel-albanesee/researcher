"""Citation extraction from synthesized Markdown, and post-synthesis validation."""
from __future__ import annotations

import logging
import re

import requests

from researcher.cache import Cache
from researcher.sources.semantic_scholar import build_ss_paper_lookup_id, resolve_paper_ss

log = logging.getLogger(__name__)

_CITATION_PATTERN = re.compile(r'\[([^\]]+)\]\((https?://[^\)]+)\)')


def extract_citations(text: str) -> list[dict]:
    """Extracts every [display](url) citation from Markdown text. Deduplicates by URL."""
    seen: set[str] = set()
    citations = []
    for display_text, url in _CITATION_PATTERN.findall(text):
        url = url.rstrip(".,;)")
        if url not in seen:
            seen.add(url)
            citations.append({"display_text": display_text, "url": url})
    return citations


def validate_citations(synthesis_text: str, cache: Cache, api_key: str = "") -> list[dict]:
    """
    Scans every [text](url) citation in the document and verifies it:
    - DOI/arXiv/SS URLs: resolved via the SS Graph API
    - Other URLs (PubMed, etc.): HTTP HEAD check — NOTE: several publishers
      block HEAD requests (403), producing false negatives here; a DOI
      resolution via Crossref would be more robust (tracked as a follow-up,
      not fixed in this pass).
    Returns a list of {url, display, status, resolved_title}.
    """
    results: list[dict] = []
    urls_seen: set[str] = set()

    for display, url in _CITATION_PATTERN.findall(synthesis_text):
        url = url.rstrip(".,;)")
        if url in urls_seen:
            continue
        urls_seen.add(url)

        lookup_id = build_ss_paper_lookup_id(url)
        if lookup_id:
            ss_data = resolve_paper_ss(url, cache, api_key)
            if ss_data and ss_data.get("title"):
                results.append({
                    "url": url, "display": display,
                    "status": "verified", "resolved_title": ss_data["title"],
                })
            else:
                results.append({"url": url, "display": display, "status": "ss_unresolved", "resolved_title": None})
        else:
            try:
                r = requests.head(url, timeout=5, allow_redirects=True)
                status = "ok" if r.status_code < 400 else f"http_{r.status_code}"
            except Exception:
                status = "unreachable"
            results.append({"url": url, "display": display, "status": status, "resolved_title": None})

    verified = sum(1 for r in results if r["status"] in ("verified", "ok"))
    bad = sum(1 for r in results if r["status"] not in ("verified", "ok"))
    log.info(f"  Citazioni: {len(results)} totali — {verified} verificate, {bad} non risolte")
    if bad:
        for r in results:
            if r["status"] not in ("verified", "ok"):
                log.warning(f"    ⚠ [{r['status']}] {r['url'][:80]}")
    return results


def citation_validation_md(results: list[dict]) -> str:
    """Formats the citation validation report as a Markdown block."""
    if not results:
        return ""
    lines = ["\n\n---\n\n## ⚠ Report Validazione Citazioni\n"]
    bad = [r for r in results if r["status"] not in ("verified", "ok")]
    if not bad:
        lines.append(f"Tutte le {len(results)} citazioni sono state verificate.\n")
    else:
        lines.append(f"**{len(bad)}/{len(results)} citazioni non risolte:**\n")
        for r in bad:
            lines.append(f"- `[{r['status']}]` {r['display']} → {r['url']}")
    return "\n".join(lines)
