"""PubMed / NCBI Entrez retrieval."""
from __future__ import annotations

import json
import logging
import urllib.error
from typing import Optional

from Bio import Entrez
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from researcher.cache import Cache, cache_key
from researcher.models import Paper, normalize_paper
from researcher.ratelimit import PUBMED as _RATE

log = logging.getLogger(__name__)


def _is_retryable_entrez(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (429, 500, 502, 503, 504)
    return False


@retry(
    retry=retry_if_exception(_is_retryable_entrez),
    wait=wait_exponential(multiplier=1, min=2, max=90),
    stop=stop_after_attempt(6),
    reraise=True,
)
def _esearch(query: str, max_results: int):
    _RATE.wait()
    handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results, sort="relevance")
    record = Entrez.read(handle)
    handle.close()
    return record


@retry(
    retry=retry_if_exception(_is_retryable_entrez),
    wait=wait_exponential(multiplier=1, min=2, max=90),
    stop=stop_after_attempt(6),
    reraise=True,
)
def _efetch(ids: list[str]):
    _RATE.wait()
    fetch_handle = Entrez.efetch(db="pubmed", id=ids, rettype="xml", retmode="xml")
    records = Entrez.read(fetch_handle)
    fetch_handle.close()
    return records


def fetch_pubmed(
    queries: list[str],
    subtopic_id: str,
    cache: Cache,
    max_results: int,
    email: str,
    api_key: str = "",
    on_event: Optional[callable] = None,
    failed_out: Optional[list] = None,
) -> list[Paper]:
    """
    `email` is required by NCBI's Entrez usage policy — callers must resolve
    it (see researcher.config.require_pubmed_email) before invoking this.
    """
    if not email:
        raise ValueError("fetch_pubmed richiede un'email di contatto (policy NCBI Entrez).")
    Entrez.email = email
    if api_key:
        Entrez.api_key = api_key

    results: list[Paper] = []
    for query in queries:
        key = cache_key("pubmed", query, max_results)
        cached = cache.get(key)
        if cached:
            results.extend(json.loads(cached))
            continue

        if on_event:
            on_event({"source": "pubmed", "type": "query", "subtopic_id": subtopic_id, "query": query})
        try:
            record = _esearch(query, max_results)
            ids = record["IdList"]
            if not ids:
                if on_event:
                    on_event({"source": "pubmed", "type": "result", "subtopic_id": subtopic_id,
                              "query": query, "count": 0})
                continue

            records = _efetch(ids)

            papers = []
            for art in records.get("PubmedArticle", []):
                med = art["MedlineCitation"]
                article = med["Article"]
                title = str(article.get("ArticleTitle", ""))
                abstract = ""
                if "Abstract" in article:
                    texts = article["Abstract"].get("AbstractText", [])
                    abstract = " ".join(str(t) for t in texts)
                year = None
                if "Journal" in article:
                    ji = article["Journal"].get("JournalIssue", {})
                    pd = ji.get("PubDate", {})
                    y = pd.get("Year", pd.get("MedlineDate", ""))
                    try:
                        year = int(str(y)[:4])
                    except (ValueError, TypeError):
                        year = None
                authors = []
                for a in article.get("AuthorList", []):
                    ln = str(a.get("LastName", ""))
                    fn = str(a.get("ForeName", ""))
                    if ln:
                        authors.append(f"{ln} {fn}".strip())
                pmid = str(med["PMID"])
                papers.append(normalize_paper("pubmed", {
                    "title": title,
                    "authors": authors,
                    "year": year,
                    "abstract": abstract,
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    "doi": "",
                    "citations": 0,
                    "subtopic_id": subtopic_id,
                }))
            cache.set(key, json.dumps(papers))
            results.extend(papers)
            if on_event:
                on_event({"source": "pubmed", "type": "result", "subtopic_id": subtopic_id,
                          "query": query, "count": len(papers)})
        except Exception as e:
            log.warning(f"  PubMed error per '{query}': {e}")
            if on_event:
                on_event({"source": "pubmed", "type": "error", "subtopic_id": subtopic_id,
                          "query": query, "error": str(e)})
            if failed_out is not None:
                failed_out.append({"source": "pubmed", "subtopic_id": subtopic_id, "query": query})
    return results
