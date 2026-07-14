"""OpenAlex retrieval."""
from __future__ import annotations

import json
import logging
from typing import Optional

import pyalex
from pyalex import Works

from researcher.cache import Cache, cache_key
from researcher.models import Paper, normalize_paper
from researcher.ratelimit import OPENALEX as _RATE

log = logging.getLogger(__name__)


def fetch_openalex(
    queries: list[str],
    subtopic_id: str,
    cache: Cache,
    max_results: int,
    email: str = "",
    on_event: Optional[callable] = None,
    failed_out: Optional[list] = None,
) -> list[Paper]:
    if email:
        pyalex.config.email = email
    results: list[Paper] = []
    for query in queries:
        key = cache_key("openalex", query, max_results)
        cached = cache.get(key)
        if cached:
            results.extend(json.loads(cached))
            continue

        if on_event:
            on_event({"source": "openalex", "type": "query", "subtopic_id": subtopic_id, "query": query})
        try:
            _RATE.wait()
            works = (
                Works()
                .search(query)
                .select(["title", "authorships", "publication_year",
                         "abstract_inverted_index", "doi",
                         "cited_by_count", "id", "concepts"])
                .get(per_page=max_results)
            )
            papers = []
            for w in works:
                # OpenAlex stores abstracts as an inverted index -> rebuild plain text
                inv = w.get("abstract_inverted_index") or {}
                if inv:
                    words = sorted(
                        [(pos, word) for word, positions in inv.items() for pos in positions]
                    )
                    abstract = " ".join(w for _, w in words)
                else:
                    abstract = ""
                authors = [
                    a["author"].get("display_name", "")
                    for a in w.get("authorships", [])
                ]
                doi = w.get("doi", "") or ""
                url = doi if doi.startswith("http") else (f"https://doi.org/{doi}" if doi else w.get("id", ""))
                concepts = [
                    c.get("display_name", "")
                    for c in (w.get("concepts") or [])[:5]
                    if c.get("display_name")
                ]
                inst_set: list[str] = []
                for a in w.get("authorships", []):
                    for inst in a.get("institutions", []):
                        name = inst.get("display_name", "")
                        if name and name not in inst_set:
                            inst_set.append(name)
                papers.append(normalize_paper("openalex", {
                    "title": w.get("title", ""),
                    "authors": authors,
                    "year": w.get("publication_year"),
                    "abstract": abstract,
                    "url": url,
                    "doi": doi,
                    "citations": w.get("cited_by_count", 0),
                    "subtopic_id": subtopic_id,
                    "concepts": concepts,
                    "affiliations": inst_set,
                }))
            cache.set(key, json.dumps(papers))
            results.extend(papers)
            if on_event:
                on_event({"source": "openalex", "type": "result", "subtopic_id": subtopic_id,
                          "query": query, "count": len(papers)})
        except Exception as e:
            log.warning(f"  OpenAlex error per '{query}': {e}")
            if on_event:
                on_event({"source": "openalex", "type": "error", "subtopic_id": subtopic_id,
                          "query": query, "error": str(e)})
            if failed_out is not None:
                failed_out.append({"source": "openalex", "subtopic_id": subtopic_id, "query": query})
    return results
