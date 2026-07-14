"""arXiv retrieval."""
from __future__ import annotations

import json
import logging
from typing import Optional

import arxiv

from researcher.cache import Cache, cache_key
from researcher.models import Paper, normalize_paper
from researcher.ratelimit import ARXIV as _RATE

log = logging.getLogger(__name__)

# arxiv>=2 deprecated Search.results() in favor of Client().results(search) —
# the original prototype used the deprecated form.
_CLIENT = arxiv.Client()


def fetch_arxiv(
    queries: list[str],
    subtopic_id: str,
    cache: Cache,
    max_results: int,
    on_event: Optional[callable] = None,
    failed_out: Optional[list] = None,
) -> list[Paper]:
    results: list[Paper] = []
    for query in queries:
        key = cache_key("arxiv", query, max_results)
        cached = cache.get(key)
        if cached:
            results.extend(json.loads(cached))
            continue

        if on_event:
            on_event({"source": "arxiv", "type": "query", "subtopic_id": subtopic_id, "query": query})
        try:
            _RATE.wait()
            search = arxiv.Search(
                query=query,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.Relevance,
            )
            papers = []
            for p in _CLIENT.results(search):
                papers.append(normalize_paper("arxiv", {
                    "title": p.title,
                    "authors": [str(a) for a in p.authors],
                    "year": p.published.year,
                    "abstract": p.summary,
                    "url": p.entry_id,
                    "doi": p.doi or "",
                    "citations": 0,
                    "subtopic_id": subtopic_id,
                }))
            cache.set(key, json.dumps(papers))
            results.extend(papers)
            if on_event:
                on_event({"source": "arxiv", "type": "result", "subtopic_id": subtopic_id,
                          "query": query, "count": len(papers)})
        except Exception as e:
            log.warning(f"  arXiv error per '{query}': {e}")
            if on_event:
                on_event({"source": "arxiv", "type": "error", "subtopic_id": subtopic_id,
                          "query": query, "error": str(e)})
            if failed_out is not None:
                failed_out.append({"source": "arxiv", "subtopic_id": subtopic_id, "query": query})
    return results
