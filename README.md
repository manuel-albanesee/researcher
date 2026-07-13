# researcher

> **Turn a raw idea into a formal, citation-backed research synthesis — deterministically.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LLM](https://img.shields.io/badge/LLM-GitHub%20Models%20API-181717?logo=github&logoColor=white)](https://docs.github.com/en/github-models)
[![Sources](https://img.shields.io/badge/sources-arXiv%20·%20PubMed%20·%20Semantic%20Scholar%20·%20OpenAlex-4c8cbf)](#accredited-sources)
[![Reproducible](https://img.shields.io/badge/runs-fully%20reproducible-2ea44f)](#why-deterministic)

`researcher` is a research automation pipeline: you give it a free-form thought
("the impact of language models on human learning"), and it returns a structured
Markdown synthesis where **every claim is backed by a verifiable citation** from
peer-reviewed literature — retrieved live from four scholarly APIs, deduplicated,
scored, and synthesized at `temperature=0`.

Unlike chat-based "deep research" tools, every run is **traceable and reproducible**:
the full decision trail (input, decomposition, queries, papers, scores) is persisted
as JSONL, and identical inputs produce identical outputs.

## How it works

```
[Your idea]
     │
     ▼
[1. Decomposition]        LLM, temperature=0
     ├─ macro topic
     ├─ 4–6 sub-questions
     └─ per-source search queries
     │
     ▼  (parallel)
[2. Retrieval]            arXiv · PubMed/Entrez · Semantic Scholar · OpenAlex
     │
     ▼
[3. Dedup + Scoring]      citations 40% · recency 20% · semantic similarity 40%
     │                    (embeddings: all-MiniLM-L6-v2, local)
     ▼
[4. Synthesis]            LLM, temperature=0 → Markdown with inline citations
     │
     ▼
[5. Persisted run]        synthesis.md · papers_all.json · trace.jsonl
```

A second stage, the **expansion pipeline**, deepens an existing synthesis:
it parses the document's citations, resolves each paper on Semantic Scholar,
walks the **citation graph** to find related work the first pass missed, and
rewrites each section with the enriched evidence base.

```bash
python expansion_pipeline.py runs/<timestamp>/synthesis.md
```

### Companion tool: `web2pdf`

Not everything worth citing lives in a paper. `web2pdf` is a polite crawler
(Playwright-rendered, robots.txt-aware, rate-limited) that archives
documentation sites and grey literature as PDFs — configurable depth,
allow/deny patterns, navigation-chrome stripping, 404 detection, optional
single-PDF merge — with the same run-folder + trace discipline as the
research pipeline.

```bash
python -m web2pdf crawl https://example.com/docs --depth 2 --out runs_pdf
```

## Quick start

```bash
git clone https://github.com/manuel-albanesee/researcher.git
cd researcher
pip install -r requirements.txt

# Authentication — uses the GitHub Models API (free with a GitHub account)
gh auth login
export GITHUB_TOKEN=$(gh auth token)          # bash/zsh
# $env:GITHUB_TOKEN = (gh auth token)         # PowerShell

# PubMed/NCBI requires a contact email for its Entrez API — bring your own
export PUBMED_EMAIL="you@example.com"          # bash/zsh
# $env:PUBMED_EMAIL = "you@example.com"        # PowerShell
```

```bash
# Direct argument
python research_pipeline.py "the impact of language models on human learning"


# Or interactive (type your thought, press ENTER twice)
python research_pipeline.py
```

> **Note:** the LLM calls go through [GitHub Models](https://docs.github.com/en/github-models)
> (`models.inference.ai.azure.com`), GitHub's official public LLM endpoint. It works
> with an OAuth token (`gh auth token`) or a classic PAT — no OpenAI/Anthropic key needed.

## Output

Every run creates a self-contained folder under `./runs/<timestamp>/`:

| File | Contents |
|---|---|
| `synthesis.md` | Final document, structured by sub-question, with inline citations |
| `papers_all.json` | Every paper retrieved, with normalized metadata and final score |
| `trace.jsonl` | Complete run trace: input, config, decomposition, queries, decisions |

## Why deterministic?

Most LLM research tools give you a different answer every time you ask.
`researcher` is built so that **a run is an artifact, not a conversation**:

- `temperature=0` on every LLM call
- Fixed local embedding model (`all-MiniLM-L6-v2`) — similarity scores never drift
- SQLite cache (`cache.db`) for all external API calls
- Search queries derive deterministically from the decomposition step
- `trace.jsonl` makes every run fully auditable and replayable

This matters when the output feeds into something that must be defended:
a literature review, a due-diligence document, a grant application.

## Accredited sources

| Source | Domain | API |
|---|---|---|
| [arXiv](https://arxiv.org) | CS / Physics / Math preprints | Official, free |
| [PubMed](https://pubmed.ncbi.nlm.nih.gov) | Biomedical | NCBI Entrez, free |
| [Semantic Scholar](https://www.semanticscholar.org) | Multi-domain + citation graph | REST, free |
| [OpenAlex](https://openalex.org) | Open-access aggregator (250M+ works) | REST, free |

## Configuration

Everything lives in the `CONFIG` dict at the top of `research_pipeline.py`:

```python
CONFIG = {
    "model": "gpt-4o",              # any GitHub Models id: gpt-4o, o3-mini, claude-3.5-sonnet, ...
    "max_results_per_source": 8,    # papers per query per source
    "min_total_papers": 10,         # threshold before synthesis starts
    "max_retry_cycles": 2,          # broaden queries if results are thin
    "weight_citations": 0.4,        # scoring weights
    "weight_recency": 0.2,
    "weight_semantic": 0.4,
    "min_year": 2015,               # drop stale literature
}
```

## Roadmap

- [ ] PDF full-text retrieval for open-access papers (beyond abstracts)
- [ ] Contradiction detection: flag sections where retrieved papers disagree
- [ ] Export to LaTeX / DOCX with formatted bibliography (BibTeX)
- [ ] Web UI on top of the run folders (each run is already a self-contained artifact)

## License

[GNU AGPL v3.0](LICENSE). You're free to use, modify, and self-host this;
if you run a modified version as a network service, the AGPL requires you
to make your source available to its users too.
