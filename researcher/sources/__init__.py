"""Retrieval adapters for each accredited source, sharing the Paper schema."""
from researcher.sources.arxiv_source import fetch_arxiv
from researcher.sources.openalex_source import fetch_openalex
from researcher.sources.pubmed_source import fetch_pubmed
from researcher.sources.semantic_scholar import (
    build_ss_paper_lookup_id,
    fetch_semantic_scholar,
    fetch_ss_citation_graph,
    fetch_ss_references_for_paper,
    get_ss_recommendations,
    resolve_paper_ss,
    resolve_papers_ss_batch,
)

__all__ = [
    "fetch_arxiv",
    "fetch_openalex",
    "fetch_pubmed",
    "fetch_semantic_scholar",
    "fetch_ss_citation_graph",
    "fetch_ss_references_for_paper",
    "get_ss_recommendations",
    "resolve_paper_ss",
    "resolve_papers_ss_batch",
    "build_ss_paper_lookup_id",
]
