"""Deduplication, scoring, and diversified selection (MMR) of retrieved papers."""
from __future__ import annotations

import logging
import math
import re
from datetime import datetime
from functools import lru_cache

from sentence_transformers import SentenceTransformer, util

from researcher.models import Paper

log = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _embedding_model(name: str) -> SentenceTransformer:
    """Lazily loaded, memoized per model name — avoids a slow import-time load on `--help`."""
    log.info(f"Caricamento embedding model '{name}'...")
    return SentenceTransformer(name)


def deduplicate(papers: list[Paper]) -> list[Paper]:
    """
    Three-tier deduplication, in priority order:
      1. DOI (most reliable)
      2. arXiv id (extracted from the URL)
      3. Normalized title (fallback)
    Keeps whichever duplicate has the most citations.
    """
    seen: dict[str, Paper] = {}
    for p in papers:
        doi = (p.get("doi") or "").strip().lower()
        if doi:
            cid = f"doi:{doi}"
        else:
            arxiv_m = re.search(r'arxiv\.org/(?:abs|pdf)/([0-9]+\.[0-9v]+)', p.get("url", ""), re.IGNORECASE)
            if arxiv_m:
                cid = f"arxiv:{arxiv_m.group(1)}"
            else:
                key = "".join(c.lower() for c in p["title"] if c.isalnum())
                if not key:
                    continue
                cid = f"title:{key}"

        if cid not in seen or p["citations"] > seen[cid]["citations"]:
            seen[cid] = p

    result = list(seen.values())
    log.info(f"  Dopo deduplicazione: {len(result)} paper unici")
    return result


def filter_by_year(papers: list[Paper], min_year: int) -> list[Paper]:
    if min_year == 0:
        return papers
    filtered = [p for p in papers if p.get("year") and p["year"] >= min_year]
    log.info(f"  Dopo filtro anno (>={min_year}): {len(filtered)} paper")
    return filtered


def score_papers(
    papers: list[Paper],
    macro_topic: str,
    *,
    embedding_model_name: str,
    weight_citations: float,
    weight_recency: float,
    weight_semantic: float,
) -> list[Paper]:
    """
    Composite score:
      - citation_score  (log-normalized 0-1, robust to citation-count outliers)
      - recency_score   (more recent year = higher score)
      - semantic_score  (embedding similarity with macro_topic)
    """
    log.info("Scoring e ranking...")
    if not papers:
        return []

    model = _embedding_model(embedding_model_name)
    topic_emb = model.encode(macro_topic, convert_to_tensor=True)
    texts = [f"{p['title']} {p['abstract'][:300]}" for p in papers]
    paper_embs = model.encode(texts, convert_to_tensor=True, show_progress_bar=False)
    semantic_scores = util.cos_sim(topic_emb, paper_embs)[0].tolist()

    max_cit = max((p["citations"] for p in papers), default=1) or 1
    current_year = datetime.now().year
    max_age = max((current_year - (p["year"] or current_year) for p in papers), default=1) or 1

    for i, p in enumerate(papers):
        cit_score = math.log1p(p["citations"]) / math.log1p(max_cit)
        age = current_year - (p["year"] or current_year)
        rec_score = 1.0 - (age / (max_age + 1))
        sem_score = float(semantic_scores[i])

        p["score"] = (
            weight_citations * cit_score +
            weight_recency * rec_score +
            weight_semantic * sem_score
        )
        p["score_detail"] = {
            "citation": round(cit_score, 3),
            "recency": round(rec_score, 3),
            "semantic": round(sem_score, 3),
        }

    papers.sort(key=lambda x: x["score"], reverse=True)
    log.info(f"  Top score: {papers[0]['score']:.3f} — '{papers[0]['title'][:60]}...'")
    return papers


def mmr_select(
    papers: list[Paper], k: int, lambda_mmr: float = 0.6, *, embedding_model_name: str
) -> list[Paper]:
    """
    Maximal Marginal Relevance: selects k papers balancing relevance and
    diversity, so the top-K aren't all near-duplicates covering the same angle.
    lambda_mmr=1.0 -> relevance only (same as sort by score)
    lambda_mmr=0.0 -> diversity only
    """
    if len(papers) <= k:
        return papers

    model = _embedding_model(embedding_model_name)
    texts = [f"{p['title']} {p['abstract'][:200]}" for p in papers]
    embs = model.encode(texts, convert_to_tensor=True, show_progress_bar=False)
    scores = [p.get("score", 0.0) for p in papers]

    # Precompute the full pairwise similarity matrix once instead of calling
    # cos_sim per candidate pair inside the selection loop (was O(k*n) tiny
    # tensor ops in the original implementation).
    sim_matrix = util.cos_sim(embs, embs)

    selected: list[int] = []
    remaining = list(range(len(papers)))

    best_first = max(remaining, key=lambda i: scores[i])
    selected.append(best_first)
    remaining.remove(best_first)

    while len(selected) < k and remaining:
        best_mmr, best_i = -1.0, -1
        for i in remaining:
            rel = scores[i]
            max_sim = max(float(sim_matrix[i][j]) for j in selected)
            mmr = lambda_mmr * rel - (1 - lambda_mmr) * max_sim
            if mmr > best_mmr:
                best_mmr, best_i = mmr, i
        if best_i < 0:
            break
        selected.append(best_i)
        remaining.remove(best_i)

    return [papers[i] for i in selected]
