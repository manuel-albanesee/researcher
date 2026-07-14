"""
Expansion pipeline: enriches an existing synthesis.md with related papers
discovered via the Semantic Scholar citation graph.

For each section:
  1. Extract its existing citations (DOI / Semantic Scholar / arXiv URLs)
  2. Resolve each citation -> metadata via the SS Graph API
  3. Fetch related papers via SS Recommendations + References
  4. Fall back to multi-source search by title if that pool is thin
  5. Deduplicate + drop papers already cited anywhere in the synthesis
  6. Score (section title as the semantic topic) + MMR
  7. LLM expands the section with the newly found papers
  8. Optional self-reflection pass
  9. Persist: {run_dir}_expanded/synthesis_expanded.md + expansion_trace.jsonl
"""
from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from researcher.cache import Cache, cache_key
from researcher.citations import extract_citations
from researcher.config import RunConfig, require_api_key
from researcher.llm import LLMClient, LLMStats
from researcher.models import Paper
from researcher.scoring import deduplicate, filter_by_year, mmr_select, score_papers
from researcher.sources import (
    build_ss_paper_lookup_id,
    fetch_arxiv,
    fetch_openalex,
    fetch_pubmed,
    fetch_semantic_scholar,
    fetch_ss_references_for_paper,
    get_ss_recommendations,
    resolve_papers_ss_batch,
)
from researcher.synthesis import get_prompt, reflect_on_section

log = logging.getLogger(__name__)


@dataclass
class ExpansionConfig:
    top_k_per_section: int = 5
    max_tokens_expand: int = 3000
    enable_reflection: bool = False
    max_citations_per_section: int = 3
    max_titles_for_search: int = 3
    skip_multisource_threshold: int = 15
    abstract_chars_expand: int = 300
    enable_mmr: bool = True
    mmr_lambda: float = 0.6
    enable_references_fetch: bool = True
    diff_mode: bool = False


# ─────────────────────────────────────────────
# ANTI-REPETITION UTILITIES
# ─────────────────────────────────────────────

def _strip_code_fences(text: str) -> str:
    """Removes a ```markdown ... ``` (or ``` ... ```) wrapper some LLM responses add."""
    text = re.sub(r'^```(?:markdown)?\s*\n', '', text.strip())
    text = re.sub(r'\n```\s*$', '', text.strip())
    return text.strip()


def _strip_leading_heading(text: str) -> str:
    """Strips leading Markdown heading lines (##, ###, ...) some LLM responses prepend."""
    lines = text.lstrip().split("\n")
    while lines and re.match(r'^#{1,4}\s+', lines[0].strip()):
        lines.pop(0)
    return "\n".join(lines).lstrip()


# ─────────────────────────────────────────────
# STEP 1 — PARSE THE EXISTING SYNTHESIS
# ─────────────────────────────────────────────

def parse_synthesis(md_path: Path) -> list[dict]:
    """Splits synthesis.md into sections using ## headers as separators."""
    text = md_path.read_text(encoding="utf-8")
    parts = re.split(r'\n(?=## )', text)
    sections = []
    for part in parts:
        part = part.strip()
        # The split regex only ever breaks right before a "## " match, so
        # every chunk except a possible leading preamble (H1 title, run-id
        # line, "---") starts with exactly "## ". Requiring that prefix here
        # — rather than the original heuristic of checking whether the title
        # happened to start with "*Run ID" — reliably drops that preamble
        # instead of misparsing it as a bogus section titled after the H1.
        if not part or not part.startswith("## "):
            continue
        lines = part.split("\n", 1)
        raw_title = lines[0][len("## "):].strip()
        raw_content = lines[1].strip() if len(lines) > 1 else ""
        content = _strip_code_fences(raw_content)
        if not raw_title:
            continue
        sections.append({
            "section_id": f"SEC{len(sections) + 1}",
            "title": raw_title,
            "content": content,
        })
    log.info(f"  Sezioni trovate: {len(sections)}")
    return sections


def collect_all_cited_urls(sections: list[dict]) -> set[str]:
    all_urls: set[str] = set()
    for sec in sections:
        for c in extract_citations(sec["content"]):
            all_urls.add(c["url"].lower())
    return all_urls


# ─────────────────────────────────────────────
# STEP 2-3 — RELATED-PAPER DISCOVERY
# ─────────────────────────────────────────────

def find_related_papers(
    citations: list[dict],
    section_title: str,
    already_cited_urls: set[str],
    cache: Cache,
    config: RunConfig,
    expansion_config: ExpansionConfig,
) -> list[Paper]:
    """
    For each citation in the section (up to N):
      (A) Batch-resolve via SS /paper/batch
      (B) For each resolved paper: SS Recommendations + SS References (if enabled)
      (C) Only if the pool is still thin: multi-source search by title
    Returns the raw pool before scoring/filtering.
    """
    pool: list[Paper] = []
    title_queries: list[str] = []
    ss_key = config.semantic_scholar_api_key

    max_cit = expansion_config.max_citations_per_section
    citations_subset = citations[:max_cit]

    resolved_papers = resolve_papers_ss_batch(
        [c["url"] for c in citations_subset], cache, api_key=ss_key, subtopic_id="expansion"
    )
    pool.extend(resolved_papers)

    for ss_paper in resolved_papers:
        if ss_paper.get("title"):
            title_queries.append(ss_paper["title"])

        url = ss_paper.get("url", "")
        ss_id = None
        lookup_id = build_ss_paper_lookup_id(url)
        if lookup_id:
            cache_k = cache_key("ss_resolve", lookup_id)
            cached = cache.get(cache_k, ttl_days=0)
            if cached:
                data = json.loads(cached)
                ss_id = data.get("paperId")

        if ss_id:
            recs = get_ss_recommendations(ss_id, cache, api_key=ss_key)
            pool.extend(recs)
            if expansion_config.enable_references_fetch:
                refs = fetch_ss_references_for_paper(ss_id, cache, api_key=ss_key)
                pool.extend(refs)

    if not title_queries:
        title_queries = [section_title]

    if len(pool) < expansion_config.skip_multisource_threshold:
        max_titles = expansion_config.max_titles_for_search
        subtopic_id = "expansion"
        tasks = []
        with ThreadPoolExecutor(max_workers=8) as executor:
            for title_q in title_queries[:max_titles]:
                queries = [title_q]
                tasks.append(executor.submit(fetch_arxiv, queries, subtopic_id, cache, config.max_results_per_source))
                tasks.append(executor.submit(
                    fetch_pubmed, queries, subtopic_id, cache, config.max_results_per_source,
                    config.pubmed_email, config.ncbi_api_key,
                ))
                tasks.append(executor.submit(
                    fetch_semantic_scholar, queries, subtopic_id, cache, config.max_results_per_source, ss_key,
                ))
                tasks.append(executor.submit(
                    fetch_openalex, queries, subtopic_id, cache, config.max_results_per_source, config.openalex_email,
                ))
            for future in as_completed(tasks):
                try:
                    pool.extend(future.result())
                except Exception as e:
                    log.debug(f"  Task retrieval espansione fallito: {e}")
    else:
        log.info(f"  Pool SS sufficiente ({len(pool)} candidati) — skip ricerca multi-source")

    unique = deduplicate(pool)
    unique = filter_by_year(unique, config.min_year)

    new_papers = [
        p for p in unique
        if p["url"].lower() not in already_cited_urls
        and (not p.get("doi") or f"https://doi.org/{p['doi']}".lower() not in already_cited_urls)
        and bool(p["title"])
    ]

    log.info(f"  [{section_title[:50]}] Pool grezzo: {len(pool)} | Unici nuovi: {len(new_papers)}")
    return new_papers


def select_top_papers(
    new_papers: list[Paper], section_title: str, config: RunConfig, expansion_config: ExpansionConfig
) -> list[Paper]:
    if not new_papers:
        return []
    scored = score_papers(
        new_papers, section_title,
        embedding_model_name=config.embedding_model,
        weight_citations=config.weight_citations,
        weight_recency=config.weight_recency,
        weight_semantic=config.weight_semantic,
    )
    k = expansion_config.top_k_per_section
    if expansion_config.enable_mmr and len(scored) > k:
        return mmr_select(
            scored, k=k, lambda_mmr=expansion_config.mmr_lambda,
            embedding_model_name=config.embedding_model,
        )
    return scored[:k]


# ─────────────────────────────────────────────
# STEP 4 — LLM EXPANSION
# ─────────────────────────────────────────────

def expand_section_content(
    client: LLMClient, section_title: str, original_content: str, new_papers: list[Paper],
    *, lang: str, expansion_config: ExpansionConfig,
) -> str:
    if expansion_config.diff_mode:
        return _expand_section_diff(client, section_title, original_content, new_papers, lang, expansion_config)
    return _expand_section_full(client, section_title, original_content, new_papers, lang, expansion_config)


def _papers_block(new_papers: list[Paper], abs_chars: int) -> str:
    return json.dumps(
        [{"id": i + 1, "title": p["title"], "authors": p["authors"][:3],
          "year": p["year"], "abstract": p["abstract"][:abs_chars],
          "url": p["url"], "citations": p["citations"]}
         for i, p in enumerate(new_papers)],
        ensure_ascii=False,
    )


def _expand_section_full(
    client: LLMClient, section_title: str, original_content: str, new_papers: list[Paper],
    lang: str, expansion_config: ExpansionConfig,
) -> str:
    papers_block = _papers_block(new_papers, expansion_config.abstract_chars_expand)
    prompt = (
        f"SEZIONE: {section_title}\n\n"
        f"TESTO ORIGINALE:\n{original_content}\n\n"
        f"NUOVI PAPER:\n{papers_block}\n\n"
        "Espandi la sezione integrando i nuovi paper."
    )
    raw = client.chat(system=get_prompt(lang, "expand"), user=prompt, max_tokens=expansion_config.max_tokens_expand)
    return _strip_leading_heading(_strip_code_fences(raw))


def _expand_section_diff(
    client: LLMClient, section_title: str, original_content: str, new_papers: list[Paper],
    lang: str, expansion_config: ExpansionConfig,
) -> str:
    papers_block = _papers_block(new_papers, expansion_config.abstract_chars_expand)
    paragraphs = [p.strip() for p in original_content.split("\n\n") if p.strip()]
    numbered_content = "\n\n".join(f"[P{i+1}] {p}" for i, p in enumerate(paragraphs))
    prompt = (
        f"SEZIONE: {section_title}\n\n"
        f"TESTO ESISTENTE (paragrafi numerati):\n{numbered_content}\n\n"
        f"NUOVI PAPER DA INTEGRARE:\n{papers_block}\n\n"
        "Scrivi SOLO i nuovi paragrafi da aggiungere."
    )
    raw = client.chat(
        system=get_prompt(lang, "expand_diff"), user=prompt,
        max_tokens=expansion_config.max_tokens_expand // 2,
    )
    return _apply_diff_to_content(original_content, raw)


def _apply_diff_to_content(original: str, diff_response: str) -> str:
    paragraphs = [p.strip() for p in original.split("\n\n") if p.strip()]

    insertions: dict[int, list[str]] = {}
    current_key: Optional[int] = None
    current_text: list[str] = []

    for line in diff_response.split("\n"):
        m_after = re.match(
            r'\[INSERISCI_DOPO_PARAGRAFO_(\d+)\]|\[INSERT_AFTER_PARAGRAPH_(\d+)\]',
            line.strip(), re.IGNORECASE,
        )
        m_end = re.match(r'\[INSERISCI_ALLA_FINE\]|\[INSERT_AT_END\]', line.strip(), re.IGNORECASE)
        if m_after or m_end:
            if current_key is not None and current_text:
                insertions.setdefault(current_key, []).append("\n".join(current_text).strip())
            if m_after:
                current_key = int(m_after.group(1) or m_after.group(2))
            else:
                current_key = len(paragraphs)
            current_text = []
        elif current_key is not None:
            current_text.append(line)

    if current_key is not None and current_text:
        insertions.setdefault(current_key, []).append("\n".join(current_text).strip())

    if not insertions:
        clean = _strip_leading_heading(_strip_code_fences(diff_response))
        return original + "\n\n" + clean

    result: list[str] = []
    for i, para in enumerate(paragraphs):
        result.append(para)
        idx = i + 1
        for new_para in insertions.get(idx, []):
            if new_para:
                result.append(new_para)
    for new_para in insertions.get(len(paragraphs), []):
        if new_para:
            result.append(new_para)

    return "\n\n".join(result)


# ─────────────────────────────────────────────
# STEP 5 — PERSISTENCE
# ─────────────────────────────────────────────

def save_expansion_run(
    original_path: Path, expanded_sections: list[dict], trace: list[dict],
    config: RunConfig, expansion_config: ExpansionConfig, llm_stats: LLMStats,
) -> Path:
    run_dir = original_path.parent
    out_dir = run_dir.parent / f"{run_dir.name}_expanded"
    out_dir.mkdir(parents=True, exist_ok=True)

    header_lines: list[str] = []
    original_text = original_path.read_text(encoding="utf-8")
    for line in original_text.split("\n"):
        if line.startswith("# ") or line.startswith("*Run ID"):
            header_lines.append(line)
        elif line.strip() == "---" and len(header_lines) < 4:
            header_lines.append(line)
        else:
            break

    parts = ["\n".join(header_lines).strip(), ""]
    parts.append(f"*Espansa: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")
    parts.append("> **Metadati espansione**\n>")
    for line in llm_stats.summary_md(config.model).split("\n"):
        parts.append(f"> {line}")
    parts.append(f"> - **Sezioni espanse**: {sum(1 for s in expanded_sections if s.get('expanded_content'))}\n")

    for sec in expanded_sections:
        parts.append(f"## {sec['title']}\n")
        parts.append(sec["expanded_content"])
        parts.append("\n---\n")

    md_content = "\n".join(parts)
    md_path = out_dir / "synthesis_expanded.md"
    md_path.write_text(md_content, encoding="utf-8")

    trace_path = out_dir / "expansion_trace.jsonl"
    with trace_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({
            "type": "run_metadata",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": config.model,
            "llm_stats": llm_stats.to_dict(),
        }, ensure_ascii=False) + "\n")
        for entry in trace:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    log.info(f"  Output salvato in: {out_dir}")
    return md_path


# ─────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────

def run_expansion_pipeline(
    synthesis_path: Path, config: RunConfig, expansion_config: Optional[ExpansionConfig] = None
) -> Path:
    expansion_config = expansion_config or ExpansionConfig()

    log.info("=" * 60)
    log.info("AVVIO EXPANSION PIPELINE")
    log.info(f"Input: {synthesis_path}")
    log.info("=" * 60)

    if not synthesis_path.exists():
        raise FileNotFoundError(f"File non trovato: {synthesis_path}")

    from researcher.config import require_pubmed_email
    require_pubmed_email(config)
    api_key = require_api_key(config)

    stats = LLMStats()
    stats.start_run()
    client = LLMClient(
        config.model, api_key, base_url=config.base_url or None,
        fallback_spec=config.fallback_model, stats=stats,
        timeout=config.llm_timeout,
    )
    cache = Cache(config.cache_db)

    try:
        log.info("STEP 1 — Parsing della sintesi...")
        sections = parse_synthesis(synthesis_path)
        if not sections:
            raise ValueError("Nessuna sezione trovata in synthesis.md")

        already_cited_urls = collect_all_cited_urls(sections)
        log.info(f"  URL già citati nella sintesi: {len(already_cited_urls)}")

        expanded_sections: list[dict] = []
        trace: list[dict] = []

        for idx, section in enumerate(sections):
            log.info("-" * 50)
            log.info(f"SEZIONE {idx + 1}/{len(sections)}: {section['title'][:70]}")

            citations = extract_citations(section["content"])
            log.info(f"  Citazioni nella sezione: {len(citations)}")

            log.info("  Ricerca paper correlati...")
            related = find_related_papers(
                citations, section["title"], already_cited_urls, cache, config, expansion_config
            )

            if not related:
                log.info("  Nessun paper nuovo trovato — sezione mantenuta invariata.")
                expanded_sections.append({"title": section["title"], "expanded_content": section["content"]})
                trace.append({
                    "section_id": section["section_id"], "title": section["title"],
                    "citations_found": len(citations), "new_papers_found": 0,
                    "new_papers_used": 0, "expanded": False,
                })
                continue

            top_papers = select_top_papers(related, section["title"], config, expansion_config)
            log.info(f"  Top-{len(top_papers)} paper selezionati per espansione")

            expanded_draft = expand_section_content(
                client, section["title"], section["content"], top_papers,
                lang=config.lang, expansion_config=expansion_config,
            )

            if expansion_config.enable_reflection:
                original_citation_papers = [
                    {
                        "title": c["display_text"],
                        "authors": [c["display_text"].split(" et al.")[0]] if "et al." in c["display_text"] else [],
                        "year": "",
                        "url": c["url"],
                    }
                    for c in citations
                ]
                all_papers_for_reflect = list(top_papers) + original_citation_papers
                raw_reflection = reflect_on_section(
                    client, section["title"], expanded_draft, all_papers_for_reflect,
                    lang=config.lang, max_tokens=expansion_config.max_tokens_expand,
                )
                expanded_final = _strip_leading_heading(_strip_code_fences(raw_reflection))
            else:
                expanded_final = expanded_draft

            new_urls = {c["url"].lower() for c in extract_citations(expanded_final)}
            already_cited_urls.update(new_urls)

            expanded_sections.append({"title": section["title"], "expanded_content": expanded_final})
            trace.append({
                "section_id": section["section_id"], "title": section["title"],
                "citations_found": len(citations), "new_papers_found": len(related),
                "new_papers_used": len(top_papers), "expanded": True,
                "new_papers": [
                    {"title": p["title"], "year": p["year"], "url": p["url"],
                     "score": p.get("score", 0), "score_detail": p.get("score_detail", {})}
                    for p in top_papers
                ],
            })

        log.info("=" * 60)
        log.info("STEP — Salvataggio risultati...")
        output_path = save_expansion_run(synthesis_path, expanded_sections, trace, config, expansion_config, stats)
    finally:
        cache.close()

    total_new = sum(e.get("new_papers_used", 0) for e in trace)
    expanded_count = sum(1 for e in trace if e.get("expanded"))
    log.info(f"  Sezioni espanse: {expanded_count}/{len(sections)}")
    log.info(f"  Nuovi paper integrati: {total_new}")
    log.info(f"  LLM: {stats.calls} chiamate, {stats.total_tokens:,} token, {stats.total_seconds:.1f}s")
    log.info(f"  Tempo totale: {stats.wall_seconds:.1f}s")
    log.info("=" * 60)
    log.info(f"EXPANSION COMPLETATA — Output: {output_path}")
    log.info("=" * 60)

    return output_path
