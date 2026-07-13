"""PubMed / NCBI Entrez retrieval."""
from __future__ import annotations

import json
import logging
import time

from Bio import Entrez

from researcher.cache import Cache, cache_key
from researcher.models import Paper, normalize_paper

log = logging.getLogger(__name__)


def fetch_pubmed(
    queries: list[str],
    subtopic_id: str,
    cache: Cache,
    max_results: int,
    email: str,
    api_key: str = "",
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

        try:
            handle = Entrez.esearch(
                db="pubmed", term=query,
                retmax=max_results, sort="relevance"
            )
            record = Entrez.read(handle)
            handle.close()
            ids = record["IdList"]
            if not ids:
                continue

            fetch_handle = Entrez.efetch(db="pubmed", id=ids, rettype="xml", retmode="xml")
            records = Entrez.read(fetch_handle)
            fetch_handle.close()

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
        except Exception as e:
            log.warning(f"  PubMed error per '{query}': {e}")
        time.sleep(0.5)
    return results
