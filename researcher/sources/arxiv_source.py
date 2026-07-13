"""arXiv retrieval."""
from __future__ import annotations

import json
import time

import arxiv

from researcher.cache import Cache, cache_key
from researcher.models import Paper, normalize_paper

# arxiv>=2 deprecated Search.results() in favor of Client().results(search) —
# the original prototype used the deprecated form.
_CLIENT = arxiv.Client()


def fetch_arxiv(queries: list[str], subtopic_id: str, cache: Cache, max_results: int) -> list[Paper]:
    results: list[Paper] = []
    for query in queries:
        key = cache_key("arxiv", query, max_results)
        cached = cache.get(key)
        if cached:
            results.extend(json.loads(cached))
            continue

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
        time.sleep(0.3)  # rate limit
    return results
