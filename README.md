# researcher

> **Turn a raw idea into a formal, citation-backed research synthesis — deterministically.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LLM](https://img.shields.io/badge/LLM-BYOK%3A%20OpenAI%20·%20Anthropic%20·%20GitHub%20Models%20·%20Ollama-181717)](#bring-your-own-key)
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
pip install -e .

# PubMed/NCBI requires a contact email for its Entrez API — bring your own
export PUBMED_EMAIL="you@example.com"          # bash/zsh
# $env:PUBMED_EMAIL = "you@example.com"        # PowerShell
```

### Bring your own key

`researcher` never bundles or defaults to anyone's API key — you always
bring your own, for whichever provider you prefer:

```bash
# GitHub Models (free tier, OAuth token via the gh CLI)
gh auth login && export GITHUB_TOKEN=$(gh auth token)
researcher run "the impact of language models on human learning"

# OpenAI
export OPENAI_API_KEY="sk-..."
researcher run --model openai://gpt-4o "your research question"

# Anthropic
export ANTHROPIC_API_KEY="sk-ant-..."
researcher run --model anthropic://claude-sonnet-5 "your research question"

# Local, no key needed
researcher run --model ollama://llama3 "your research question"
```

`researcher config init` saves your preferred model/language/PubMed email to
`~/.config/researcher/config.toml` so you don't need to pass flags every
time — it never asks for or stores an API key, only ever env vars or an
explicit `--api-key` per run. Check a key works with:

```bash
researcher config test-key --model openai://gpt-4o
```

Or interactively (type your thought, press ENTER twice):

```bash
researcher run
```

> Legacy entry points `python research_pipeline.py "..."` and
> `python expansion_pipeline.py runs/<ts>/synthesis.md` still work — they
> delegate to the same CLI under the hood.

## Tutorial: your first research run

A complete walkthrough, from zero to a citation-backed Markdown synthesis, in about 5 minutes.

### 1. Install

```bash
git clone https://github.com/manuel-albanese/researcher.git
cd researcher
pip install -e .
```

### 2. Give PubMed a contact email

NCBI's Entrez API (used for PubMed) requires an email address to identify who's calling it:

```bash
export PUBMED_EMAIL="you@example.com"          # bash/zsh
$env:PUBMED_EMAIL = "you@example.com"          # PowerShell
```

### 3. Pick a model — no paid key needed to start

The fastest way to try `researcher` without paying for an API key is GitHub Models, free with a GitHub account:

```bash
gh auth login && export GITHUB_TOKEN=$(gh auth token)
```

Any other BYOK provider works the same way — see [Bring your own key](#bring-your-own-key) above.

### 4. Run your first synthesis

```bash
researcher run "the impact of language models on human learning"
```

This will:
1. Decompose your question into 4–6 sub-questions and per-source search queries (LLM call, `temperature=0`)
2. Query arXiv, PubMed, Semantic Scholar and OpenAlex in parallel
3. Deduplicate and score every paper retrieved
4. Synthesize a Markdown document with inline citations

Expect a couple of minutes — most of the time goes to waiting on the four scholarly APIs, not the LLM.

### 5. Read the result

Everything lands in a timestamped folder:

```
runs/2026-07-13_142301/
├── synthesis.md       ← your answer, structured by sub-question, every claim cited
├── papers_all.json    ← every paper retrieved, normalized + scored
└── trace.jsonl        ← full decision trail: decomposition, queries, scoring
```

Open `synthesis.md` first — that's the deliverable.

### 6. (Optional) Check the citations actually say what's claimed

```bash
researcher run --verify-claims "the impact of language models on human learning"
```

Each cited paragraph gets tagged `[OK]` / `[~]` (partial) / `[!]` (unsupported), plus a summary at the end — at the cost of one extra LLM call per citation.

### 7. (Optional) Export for a document you need to hand off

```bash
researcher export runs/<timestamp>/ --bibtex     # references.bib
researcher export runs/<timestamp>/ --docx       # synthesis.docx
```

### 8. (Optional) Go deeper on a topic

If a synthesis undersells a subtopic, the expansion pipeline walks the citation graph from the papers you already have to pull in related work, then rewrites the affected sections:

```bash
python expansion_pipeline.py runs/<timestamp>/synthesis.md
```

### 9. Stop retyping flags

```bash
researcher config init
```

Saves your model/language/PubMed email to `~/.config/researcher/config.toml` — it never stores an API key, only ever env vars or an explicit `--api-key` per run.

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

## Claim verification

Every citation validator out there (including this project's own
`enable_citation_validation`) checks that a URL *resolves* — not that the
paper actually *says* what the text attributes to it. `--verify-claims`
closes that gap: for every paragraph with a citation, it asks the model to
judge whether the cited paper's abstract actually supports the claim, and
tags each one `[OK]` / `[~]` (partial) / `[!]` (unsupported) inline, plus a
summary report at the end of the document.

```bash
researcher run --verify-claims "your research question"
```

This costs one extra LLM call per (paragraph, citation) pair — on your own
key, hence opt-in rather than default-on.

## Export

```bash
researcher export runs/<timestamp>/ --bibtex          # references.bib
researcher export runs/<timestamp>/ --docx            # synthesis.docx (needs: pip install researcher[export])
```

## Accredited sources

| Source | Domain | API |
|---|---|---|
| [arXiv](https://arxiv.org) | CS / Physics / Math preprints | Official, free |
| [PubMed](https://pubmed.ncbi.nlm.nih.gov) | Biomedical | NCBI Entrez, free |
| [Semantic Scholar](https://www.semanticscholar.org) | Multi-domain + citation graph | REST, free |
| [OpenAlex](https://openalex.org) | Open-access aggregator (250M+ works) | REST, free |

## Configuration

Precedence: **CLI flags > environment variables > `~/.config/researcher/config.toml` > defaults.**
No source-editing required. Run `researcher config init` for a short wizard,
or write the file yourself:

```toml
model = "openai://gpt-4o"
lang = "en"
pubmed_email = "you@example.com"
```

Every `RunConfig` field (scoring weights, retrieval thresholds, synthesis
mode, token budgets, ...) can be set the same way — see
`researcher/config.py` for the full list and each field's env var. The most
common ones also have a CLI flag directly, e.g.:

```bash
researcher run --model anthropic://claude-sonnet-5 --lang it --no-citation-graph "your topic"
```

## Development

```bash
pip install -e ".[dev]"
pytest                                            # unit tests (offline, no API calls)
ruff check researcher tests                       # lint
```

## Roadmap

- [x] Claim<->citation verification (`--verify-claims`)
- [x] Export with formatted bibliography (BibTeX, DOCX)
- [ ] PDF full-text retrieval for open-access papers (beyond abstracts)
- [ ] Contradiction detection: flag sections where retrieved papers disagree
- [ ] `web2pdf` crawls as a fifth, non-academic source ("grey literature")
- [ ] Export to LaTeX / PDF
- [ ] Web UI on top of the run folders (each run is already a self-contained artifact)

## License

[GNU AGPL v3.0](LICENSE). You're free to use, modify, and self-host this;
if you run a modified version as a network service, the AGPL requires you
to make your source available to its users too.
