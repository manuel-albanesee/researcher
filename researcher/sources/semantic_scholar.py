"""Semantic Scholar retrieval, paper resolution, and citation-graph traversal."""
from __future__ import annotations

import json
import logging
import re
from typing import Optional

import requests

from researcher.cache import Cache, cache_key
from researcher.http import http_get
from researcher.models import Paper, normalize_paper
from researcher.ratelimit import SEMANTIC_SCHOLAR as _RATE

log = logging.getLogger(__name__)

SS_FIELDS = "title,authors,year,abstract,externalIds,citationCount,url"


def _extract_ss_id_from_url(url: str) -> Optional[str]:
    """Extracts the Semantic Scholar paper id (40-char hex) from a semanticscholar.org URL."""
    m = re.search(r'semanticscholar\.org/paper/[^/]+/([a-f0-9]{40})', url)
    if m:
        return m.group(1)
    m = re.search(r'semanticscholar\.org/paper/([a-f0-9]{40})', url)
    if m:
        return m.group(1)
    m = re.search(r'semanticscholar\.org/paper/[^/]+/([A-Za-z0-9]{6,})', url)
    if m:
        return m.group(1)
    return None


def build_ss_paper_lookup_id(url: str) -> Optional[str]:
    """Builds the SS Graph API lookup id from a URL: DOI:{...}, ARXIV:{...}, or an SS hash."""
    url_lower = url.lower()
    if "doi.org/" in url_lower:
        doi = re.sub(r'^https?://doi\.org/', '', url, flags=re.IGNORECASE).strip()
        if doi:
            return f"DOI:{doi}"
    arxiv_m = re.search(r'arxiv\.org/(?:abs|pdf)/([0-9]+\.[0-9v]+)', url, re.IGNORECASE)
    if arxiv_m:
        return f"ARXIV:{arxiv_m.group(1)}"
    ss_id = _extract_ss_id_from_url(url)
    if ss_id:
        return ss_id
    return None


def _ss_paper_to_normalized(ss_data: dict, subtopic_id: str = "expansion") -> Paper:
    doi = (ss_data.get("externalIds") or {}).get("DOI", "")
    authors = [a.get("name", "") for a in (ss_data.get("authors") or [])]
    url = ss_data.get("url", "") or (f"https://doi.org/{doi}" if doi else "")
    return normalize_paper("semantic_scholar", {
        "title": ss_data.get("title", ""),
        "authors": authors,
        "year": ss_data.get("year"),
        "abstract": ss_data.get("abstract", "") or "",
        "url": url,
        "doi": doi,
        "citations": ss_data.get("citationCount", 0) or 0,
        "subtopic_id": subtopic_id,
    })


def _headers(api_key: str) -> dict:
    return {"x-api-key": api_key} if api_key else {}


def fetch_semantic_scholar(
    queries: list[str],
    subtopic_id: str,
    cache: Cache,
    max_results: int,
    api_key: str = "",
    on_event: Optional[callable] = None,
    failed_out: Optional[list] = None,
) -> list[Paper]:
    """
    `on_event(dict)` is an optional hook for CLI-visible activity (query start,
    result count, error) — see `researcher.pipeline` for the event shape.
    `failed_out`, if given, collects queries that exhausted retries so the
    pipeline can retry them again later instead of silently dropping them.
    """
    results: list[Paper] = []
    base_url = "https://api.semanticscholar.org/graph/v1/paper/search"

    for query in queries:
        key = cache_key("semantic", query, max_results)
        cached = cache.get(key)
        if cached:
            results.extend(json.loads(cached))
            continue

        if on_event:
            on_event({"source": "semantic_scholar", "type": "query", "subtopic_id": subtopic_id, "query": query})
        try:
            _RATE.wait()
            resp = http_get(base_url, params={
                "query": query,
                "limit": max_results,
                "fields": SS_FIELDS,
            }, headers=_headers(api_key), timeout=15)
            data = resp.json() or {}
            papers = []
            for p in data.get("data", []) or []:
                doi = (p.get("externalIds") or {}).get("DOI", "")
                papers.append(normalize_paper("semantic_scholar", {
                    "title": p.get("title"),
                    "authors": [a.get("name", "") for a in (p.get("authors") or [])],
                    "year": p.get("year"),
                    "abstract": p.get("abstract"),
                    "url": p.get("url"),
                    "doi": doi,
                    "citations": p.get("citationCount"),
                    "subtopic_id": subtopic_id,
                }))
            cache.set(key, json.dumps(papers))
            results.extend(papers)
            if on_event:
                on_event({"source": "semantic_scholar", "type": "result", "subtopic_id": subtopic_id,
                          "query": query, "count": len(papers)})
        except Exception as e:
            log.warning(f"  SemanticScholar error per '{query}': {e}")
            if on_event:
                on_event({"source": "semantic_scholar", "type": "error", "subtopic_id": subtopic_id,
                          "query": query, "error": str(e)})
            if failed_out is not None:
                failed_out.append({"source": "semantic_scholar", "subtopic_id": subtopic_id, "query": query})
    return results


def resolve_paper_ss(url: str, cache: Cache, api_key: str = "") -> Optional[dict]:
    """Resolves a URL to paper metadata via the SS Graph API. Cached without TTL (stable data)."""
    lookup_id = build_ss_paper_lookup_id(url)
    if not lookup_id:
        return None

    cache_k = cache_key("ss_resolve", lookup_id)
    cached = cache.get(cache_k, ttl_days=0)
    if cached:
        data = json.loads(cached)
        return data if data else None

    ss_url = f"https://api.semanticscholar.org/graph/v1/paper/{lookup_id}"
    try:
        _RATE.wait()
        resp = http_get(ss_url, params={"fields": SS_FIELDS}, headers=_headers(api_key), timeout=15)
        data = resp.json()
        cache.set(cache_k, json.dumps(data))
        return data
    except Exception as e:
        log.debug(f"  SS resolve fallito per '{lookup_id}': {e}")
        cache.set(cache_k, json.dumps({}))
        return None


def get_ss_recommendations(ss_paper_id: str, cache: Cache, api_key: str = "") -> list[Paper]:
    """Retrieves related papers via the SS Recommendations API."""
    cache_k = cache_key("ss_recommendations", ss_paper_id)
    cached = cache.get(cache_k, ttl_days=60)
    if cached:
        return json.loads(cached)

    rec_url = f"https://api.semanticscholar.org/recommendations/v1/papers/forpaper/{ss_paper_id}"
    try:
        _RATE.wait()
        resp = http_get(
            rec_url, params={"fields": SS_FIELDS, "limit": 10}, headers=_headers(api_key), timeout=15
        )
        papers = [
            _ss_paper_to_normalized(p)
            for p in (resp.json() or {}).get("recommendedPapers", []) or []
            if p.get("title")
        ]
        cache.set(cache_k, json.dumps(papers))
        return papers
    except Exception as e:
        log.debug(f"  SS Recommendations fallita per {ss_paper_id}: {e}")
        cache.set(cache_k, json.dumps([]))
        return []


def fetch_ss_citation_graph(
    papers: list[Paper],
    cache: Cache,
    max_papers: int = 8,
    api_key: str = "",
    subtopic_id: str = "citation_graph",
    on_event: Optional[callable] = None,
) -> list[Paper]:
    """
    Given a list of papers, retrieves their REFERENCES via the SS batch API.
    Captures seminal papers that keyword search misses because they don't
    show up in queries but are cited by the papers already found.
    """
    ids_to_query: list[str] = []
    for p in papers[:max_papers]:
        doi = (p.get("doi") or "").strip()
        if doi:
            ids_to_query.append(f"DOI:{doi}")
            continue
        arxiv_m = re.search(r'arxiv\.org/(?:abs|pdf)/([0-9]+\.[0-9v]+)', p.get("url", ""), re.IGNORECASE)
        if arxiv_m:
            ids_to_query.append(f"ARXIV:{arxiv_m.group(1)}")

    if not ids_to_query:
        log.info("  Citation graph: nessun paper con DOI/arXiv ID, skip.")
        return []

    cache_k = cache_key("citation_graph_batch", sorted(ids_to_query))
    cached = cache.get(cache_k, ttl_days=60)
    if cached:
        return json.loads(cached)

    batch_url = "https://api.semanticscholar.org/graph/v1/paper/batch"
    ref_fields = (
        "references.title,references.authors,references.year,references.abstract,"
        "references.externalIds,references.citationCount,references.url"
    )
    headers = {"Content-Type": "application/json", **_headers(api_key)}

    if on_event:
        on_event({"source": "semantic_scholar", "type": "query", "subtopic_id": subtopic_id,
                  "query": f"citation graph ({len(ids_to_query)} paper)"})
    try:
        _RATE.wait()
        resp = requests.post(
            batch_url, json={"ids": ids_to_query}, params={"fields": ref_fields},
            headers=headers, timeout=30,
        )
        resp.raise_for_status()
        # The SS batch endpoint can return a bare `null` body (200 status) when
        # it can't process the batch under load — guard rather than iterate None.
        batch_data = resp.json()
        new_papers: list[Paper] = []
        for entry in (batch_data or []):
            if not entry:
                continue
            for ref in entry.get("references", []):
                if ref.get("title"):
                    new_papers.append(_ss_paper_to_normalized(ref, subtopic_id))
        cache.set(cache_k, json.dumps(new_papers))
        log.info(f"  Citation graph: {len(new_papers)} referenze da {len(ids_to_query)} paper top")
        return new_papers
    except Exception as e:
        log.warning(f"  Citation graph batch fallito: {e}")
        if on_event:
            on_event({"source": "semantic_scholar", "type": "error", "subtopic_id": subtopic_id,
                      "query": "citation graph", "error": str(e)})
        return []


def fetch_ss_references_for_paper(
    ss_paper_id: str, cache: Cache, api_key: str = "", subtopic_id: str = "expansion"
) -> list[Paper]:
    """Retrieves the BIBLIOGRAPHY of a paper via SS /paper/{id}/references."""
    cache_k = cache_key("ss_references", ss_paper_id)
    cached = cache.get(cache_k, ttl_days=60)
    if cached:
        return json.loads(cached)

    ref_url = f"https://api.semanticscholar.org/graph/v1/paper/{ss_paper_id}/references"
    try:
        _RATE.wait()
        resp = http_get(
            ref_url, params={"fields": SS_FIELDS, "limit": 20}, headers=_headers(api_key), timeout=15
        )
        papers = []
        for item in (resp.json() or {}).get("data", []) or []:
            ref = item.get("citedPaper", {}) or {}
            if ref.get("title"):
                papers.append(_ss_paper_to_normalized(ref, subtopic_id))
        cache.set(cache_k, json.dumps(papers))
        log.debug(f"  SS References per {ss_paper_id[:12]}...: {len(papers)} paper")
        return papers
    except Exception as e:
        log.debug(f"  SS References fallita per {ss_paper_id}: {e}")
        cache.set(cache_k, json.dumps([]))
        return []


def resolve_papers_ss_batch(
    urls: list[str], cache: Cache, api_key: str = "", subtopic_id: str = "expansion"
) -> list[Paper]:
    """Resolves multiple URLs at once via SS /paper/batch (up to 500 ids per call)."""
    id_to_url: dict[str, str] = {}
    for url in urls:
        lid = build_ss_paper_lookup_id(url)
        if lid:
            id_to_url[lid] = url

    if not id_to_url:
        return []

    results: list[Paper] = []
    ids_to_fetch: list[str] = []
    for lid in id_to_url:
        cache_k = cache_key("ss_resolve", lid)
        cached = cache.get(cache_k, ttl_days=0)
        if cached:
            data = json.loads(cached)
            if data and data.get("title"):
                results.append(_ss_paper_to_normalized(data, subtopic_id))
        else:
            ids_to_fetch.append(lid)

    if not ids_to_fetch:
        return results

    batch_url = "https://api.semanticscholar.org/graph/v1/paper/batch"
    headers = {"Content-Type": "application/json", **_headers(api_key)}

    try:
        _RATE.wait()
        resp = requests.post(
            batch_url, json={"ids": ids_to_fetch}, params={"fields": SS_FIELDS},
            headers=headers, timeout=30,
        )
        resp.raise_for_status()
        # As above: batch endpoint can return `null` instead of a list under load.
        batch_data = resp.json() or []
        for lid, entry in zip(ids_to_fetch, batch_data):
            cache_k = cache_key("ss_resolve", lid)
            if entry and entry.get("title"):
                cache.set(cache_k, json.dumps(entry))
                results.append(_ss_paper_to_normalized(entry, subtopic_id))
            else:
                cache.set(cache_k, json.dumps({}))
        log.debug(f"  SS Batch resolve: {len(results)} paper risolti")
    except Exception as e:
        log.warning(f"  SS Batch resolve fallito: {e}")
        # Fallback: serial resolution for papers not yet cached
        for lid in ids_to_fetch:
            url = id_to_url.get(lid, "")
            data = resolve_paper_ss(url, cache, api_key)
            if data and data.get("title"):
                results.append(_ss_paper_to_normalized(data, subtopic_id))

    return results
