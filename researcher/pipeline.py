"""Pipeline orchestration: retrieval, citation-graph expansion, scoring, synthesis, persistence."""
from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from researcher.cache import Cache
from researcher.citations import citation_validation_md, validate_citations
from researcher.config import RunConfig, require_api_key, require_pubmed_email
from researcher.llm import LLMClient, LLMStats
from researcher.models import Paper
from researcher.ratelimit import tune_pubmed, tune_semantic_scholar
from researcher.scoring import deduplicate, filter_by_year, mmr_select, score_papers
from researcher.sources import (
    fetch_arxiv,
    fetch_openalex,
    fetch_pubmed,
    fetch_semantic_scholar,
    fetch_ss_citation_graph,
)
from researcher.synthesis import decompose_thought, rewrite_queries, synthesize, synthesize_hierarchical
from researcher.verification import inject_verification_badges, verification_summary_md, verify_claims

log = logging.getLogger(__name__)

ProgressCallback = Callable[[str, dict], None]


def _noop_progress(step: str, data: dict) -> None:
    pass


#: source name -> fetch fn, used both for the initial pass and for retrying
#: individually-failed queries later (see `_retry_failed_queries`).
_SOURCE_FN = {
    "arxiv": fetch_arxiv,
    "pubmed": fetch_pubmed,
    "semantic_scholar": fetch_semantic_scholar,
    "openalex": fetch_openalex,
}


def _source_kwargs(source: str, config: RunConfig) -> dict:
    if source == "pubmed":
        return {"email": config.pubmed_email, "api_key": config.ncbi_api_key}
    if source == "semantic_scholar":
        return {"api_key": config.semantic_scholar_api_key}
    if source == "openalex":
        return {"email": config.openalex_email}
    return {}


def _retry_failed_queries(
    failed: list[dict], config: RunConfig, cache: Cache,
    on_event: Optional[Callable[[dict], None]], max_passes: int = 3,
) -> list[Paper]:
    """
    Queries that exhausted their own HTTP-level retries (still rate-limited
    after tenacity's backoff) land here instead of being silently dropped --
    a transient 429 storm on one source shouldn't cost a subtopic all its
    papers. Waits get longer each pass so a saturated API has time to recover.
    """
    recovered: list[Paper] = []
    pending = list(failed)
    for attempt in range(1, max_passes + 1):
        if not pending:
            break
        wait_s = 15 * attempt
        log.info(f"  {len(pending)} query rate-limited: nuovo tentativo tra {wait_s}s (round {attempt})")
        if on_event:
            on_event({"type": "retry_wait", "seconds": wait_s, "pending": len(pending), "attempt": attempt})
        time.sleep(wait_s)

        still_failed: list[dict] = []
        for item in pending:
            fn = _SOURCE_FN.get(item["source"])
            if fn is None:
                continue
            kwargs = _source_kwargs(item["source"], config)
            papers = fn(
                [item["query"]], item["subtopic_id"], cache, config.max_results_per_source,
                **kwargs, on_event=on_event, failed_out=still_failed,
            )
            recovered.extend(papers)
        pending = still_failed

    if pending:
        log.warning(f"  {len(pending)} query non recuperate dopo i retry di rate-limit.")
        if on_event:
            on_event({"type": "retry_gave_up", "pending": len(pending)})
    return recovered


def retrieve_all_sources(
    decomposed: dict, config: RunConfig, cache: Cache, client: Optional[LLMClient] = None,
    on_event: Optional[Callable[[dict], None]] = None,
) -> list[Paper]:
    """
    Parallel retrieval across all sources. If `client` and
    `config.enable_query_rewrite` are True, rewrites queries for subtopics that
    return fewer than `config.min_papers_per_subtopic` results. Queries that
    hit a wall of 429s are retried (paced further apart) instead of being
    dropped -- see `_retry_failed_queries`.
    """
    log.info("STEP 2 -- Retrieval parallelo da tutte le sorgenti...")
    all_papers: list[Paper] = []
    papers_by_subtopic: dict[str, list[Paper]] = {}
    failed: list[dict] = []

    def _fetch_subtopic(subtopic: dict) -> list[Paper]:
        sid = subtopic["id"]
        queries = subtopic["queries"]
        sub_papers: list[Paper] = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(fetch_arxiv, queries, sid, cache, config.max_results_per_source,
                          on_event, failed),
                ex.submit(
                    fetch_pubmed, queries, sid, cache, config.max_results_per_source,
                    config.pubmed_email, config.ncbi_api_key, on_event, failed,
                ),
                ex.submit(
                    fetch_semantic_scholar, queries, sid, cache, config.max_results_per_source,
                    config.semantic_scholar_api_key, on_event, failed,
                ),
                ex.submit(
                    fetch_openalex, queries, sid, cache, config.max_results_per_source,
                    config.openalex_email, on_event, failed,
                ),
            ]
            for f in as_completed(futs):
                try:
                    sub_papers.extend(f.result())
                except Exception as e:
                    log.warning(f"  Task retrieval fallito ({sid}): {e}")
        return sub_papers

    with ThreadPoolExecutor(max_workers=4) as executor:
        fut_map = {executor.submit(_fetch_subtopic, st): st for st in decomposed["subtopics"]}
        for future in as_completed(fut_map):
            st = fut_map[future]
            try:
                results = future.result()
                papers_by_subtopic[st["id"]] = results
                all_papers.extend(results)
            except Exception as e:
                log.warning(f"  Subtopic {st['id']} fallito: {e}")

    if client and config.enable_query_rewrite:
        threshold = config.min_papers_per_subtopic
        for st in decomposed["subtopics"]:
            sid = st["id"]
            current = papers_by_subtopic.get(sid, [])
            unique_current = list({p["title"]: p for p in current}.values())
            if len(unique_current) < threshold:
                log.info(f"  Query rewriting per '{sid}' ({len(unique_current)} paper trovati)...")
                new_queries = rewrite_queries(client, st, unique_current, lang=config.lang)
                if new_queries:
                    rewritten = _fetch_subtopic({"id": sid, "queries": new_queries})
                    all_papers.extend(rewritten)
                    log.info(f"    +{len(rewritten)} paper con query riscritte")

    if failed:
        all_papers.extend(_retry_failed_queries(failed, config, cache, on_event))

    log.info(f"  Paper grezzi recuperati: {len(all_papers)}")
    return all_papers


def save_run(
    thought: str,
    decomposed: dict,
    papers: list[Paper],
    synthesis_text: str,
    config: RunConfig,
    llm_stats: LLMStats,
    outline: Optional[dict] = None,
    citation_report: Optional[list] = None,
    claim_report: Optional[list] = None,
) -> Path:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(config.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    trace = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": config.redacted(),
        "input": thought,
        "decomposed": decomposed,
        "papers_count": len(papers),
        "top_papers": papers[:20],
        "llm_stats": llm_stats.to_dict(),
        "citation_report": citation_report or [],
        "claim_report": claim_report or [],
    }
    with open(run_dir / "trace.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False) + "\n")

    with open(run_dir / "papers_all.json", "w", encoding="utf-8") as f:
        json.dump(papers, f, ensure_ascii=False, indent=2)

    if outline is not None:
        with open(run_dir / "outline.json", "w", encoding="utf-8") as f:
            json.dump(outline, f, ensure_ascii=False, indent=2)

    md_path = run_dir / "synthesis.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# {decomposed['macro_topic']}\n\n")
        f.write(f"*Run ID: {run_id} — Generato: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n\n")
        f.write("> **Metadati generazione**\n>\n")
        for line in llm_stats.summary_md(config.model).split("\n"):
            f.write(f"> {line}\n")
        f.write(f"> - **Paper analizzati**: {len(papers)}\n")
        f.write("\n---\n\n")
        f.write(synthesis_text)
        if citation_report:
            bad = [r for r in citation_report if r["status"] not in ("verified", "ok")]
            if bad:
                f.write(citation_validation_md(citation_report))
        if claim_report:
            f.write(verification_summary_md(claim_report))

    log.info(f"  Run salvata in: {run_dir}")
    return md_path


def run_pipeline(
    thought: str, config: RunConfig, *, on_progress: ProgressCallback = _noop_progress
) -> Path:
    """
    Main entry point. Takes the user's raw thought and a `RunConfig` — built
    once per call and never mutated afterwards, unlike the original
    module-level `CONFIG` dict — and returns the path to the final document.
    """
    log.info("=" * 60)
    log.info("AVVIO PIPELINE DI RICERCA")
    log.info(f"Input: {thought[:100]}...")
    log.info("=" * 60)

    require_pubmed_email(config)
    api_key = require_api_key(config)

    stats = LLMStats()
    stats.start_run()
    client = LLMClient(
        config.model, api_key,
        base_url=config.base_url or None,
        fallback_spec=config.fallback_model,
        stats=stats,
        timeout=config.llm_timeout,
    )
    cache = Cache(config.cache_db)

    try:
        on_progress("decompose", {})
        decomposed = decompose_thought(
            client, thought, lang=config.lang, max_tokens=config.max_tokens_decompose
        )

        # min_year is relaxed locally across retry cycles below. Since `config`
        # is a fresh, local RunConfig for this call (not a shared global), this
        # never leaks into any other run — unlike the original prototype, which
        # mutated a module-level CONFIG dict in place.
        min_year = config.min_year
        all_papers: list[Paper] = []
        tune_pubmed(bool(config.ncbi_api_key))
        tune_semantic_scholar(bool(config.semantic_scholar_api_key))

        on_progress("retrieve", {})
        for cycle in range(config.max_retry_cycles + 1):
            papers = retrieve_all_sources(
                decomposed, config, cache, client=client,
                on_event=lambda ev: on_progress("retrieve", ev),
            )
            all_papers.extend(papers)

            unique = deduplicate(all_papers)
            filtered = filter_by_year(unique, min_year)

            if len(filtered) >= config.min_total_papers:
                all_papers = filtered
                break

            if cycle < config.max_retry_cycles:
                log.warning(f"  Solo {len(filtered)} paper trovati, ciclo {cycle+1} — allargo le query...")
                min_year = max(0, min_year - 5)
        else:
            all_papers = deduplicate(all_papers)
            log.warning(f"  Risultati finali dopo retry: {len(all_papers)} paper")

        if config.enable_citation_graph and all_papers:
            on_progress("citation_graph", {})
            log.info("STEP 2b — Citation graph expansion...")
            temp_scored = score_papers(
                list(all_papers), decomposed["macro_topic"],
                embedding_model_name=config.embedding_model,
                weight_citations=config.weight_citations,
                weight_recency=config.weight_recency,
                weight_semantic=config.weight_semantic,
            )
            graph_papers = fetch_ss_citation_graph(
                temp_scored, cache,
                max_papers=config.citation_graph_max_papers,
                api_key=config.semantic_scholar_api_key,
                subtopic_id="citation_graph",
                on_event=lambda ev: on_progress("citation_graph", ev),
            )
            if graph_papers:
                combined = deduplicate(all_papers + graph_papers)
                combined = filter_by_year(combined, min_year)
                log.info(f"  Pool dopo citation graph: {len(combined)} paper (+{len(combined)-len(all_papers)})")
                all_papers = combined

        on_progress("score", {})
        scored_papers = score_papers(
            all_papers, decomposed["macro_topic"],
            embedding_model_name=config.embedding_model,
            weight_citations=config.weight_citations,
            weight_recency=config.weight_recency,
            weight_semantic=config.weight_semantic,
        )
        if config.enable_mmr and len(scored_papers) > config.mmr_top_k:
            log.info(f"  MMR: selezione {config.mmr_top_k} paper diversificati (λ={config.mmr_lambda})...")
            scored_papers = mmr_select(
                scored_papers, k=config.mmr_top_k, lambda_mmr=config.mmr_lambda,
                embedding_model_name=config.embedding_model,
            )

        on_progress("synthesize", {})
        outline: Optional[dict] = None
        if config.hierarchical_synthesis:
            outline, synthesis_text = synthesize_hierarchical(
                client, decomposed, scored_papers, lang=config.lang,
                max_tokens_outline=config.max_tokens_outline,
                max_tokens_section=config.max_tokens_section,
                abstract_chars=config.abstract_chars_synthesis,
                enable_reflection=config.enable_reflection,
            )
        else:
            synthesis_text = synthesize(
                client, decomposed, scored_papers, lang=config.lang,
                max_tokens=config.max_tokens_synthesize,
                abstract_chars=config.abstract_chars_simple,
            )

        citation_report: Optional[list] = None
        if config.enable_citation_validation:
            on_progress("validate", {})
            log.info("STEP 4b — Validazione citazioni...")
            citation_report = validate_citations(synthesis_text, cache, config.semantic_scholar_api_key)

        claim_report: Optional[list] = None
        if config.enable_claim_verification:
            on_progress("verify_claims", {})
            log.info("STEP 4c — Verifica claim <-> citazione...")
            claim_report = verify_claims(
                synthesis_text, client, cache, lang=config.lang,
                semantic_scholar_api_key=config.semantic_scholar_api_key,
                max_tokens=config.claim_verification_max_tokens,
            )
            synthesis_text = inject_verification_badges(synthesis_text, claim_report)

        on_progress("save", {})
        output_path = save_run(
            thought, decomposed, scored_papers, synthesis_text, config, stats,
            outline=outline, citation_report=citation_report, claim_report=claim_report,
        )
    finally:
        cache.close()

    log.info("=" * 60)
    log.info(f"PIPELINE COMPLETATA — Output: {output_path}")
    log.info(f"  LLM: {stats.calls} chiamate, {stats.total_tokens:,} token, {stats.total_seconds:.1f}s")
    log.info(f"  Tempo totale: {stats.wall_seconds:.1f}s")
    log.info("=" * 60)

    on_progress("done", {"output_path": str(output_path)})
    return output_path


def list_runs(output_dir: str) -> list[dict]:
    """Returns lightweight metadata for every run found under output_dir."""
    run_dirs = sorted(Path(output_dir).glob("*/trace.jsonl"), reverse=True)
    runs = []
    for t_path in run_dirs:
        try:
            trace = json.loads(t_path.read_text(encoding="utf-8").split("\n")[0])
            runs.append({
                "run_id": trace.get("run_id", t_path.parent.name),
                "topic": trace.get("decomposed", {}).get("macro_topic", "?"),
                "papers_count": trace.get("papers_count", "?"),
                "llm_stats": trace.get("llm_stats", {}),
            })
        except Exception:
            runs.append({
                "run_id": t_path.parent.name, "topic": "(trace non leggibile)",
                "papers_count": "?", "llm_stats": {},
            })
    return runs
