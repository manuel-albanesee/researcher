"""Command-line interface for researcher."""
from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.live import Live
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text

from researcher import __version__
from researcher.config import RunConfig, init_config_interactive, load_config, require_api_key
from researcher.expansion import ExpansionConfig, run_expansion_pipeline
from researcher.export import to_bibtex, to_docx
from researcher.llm import test_key
from researcher.pipeline import list_runs, run_pipeline

# Some Windows consoles run Python with stdout/stderr locked to a legacy
# codepage (e.g. cp1252) in strict error mode: any output containing a
# character outside that codepage (an arrow, a checkmark, ...) crashes the
# whole process instead of just looking wrong. Reconfiguring with
# errors="replace" turns that crash into a harmless "?" — this must happen
# before the Console below is constructed.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

# legacy_windows=False additionally avoids Rich's raw Win32 console text API
# (which bypasses the reconfiguration above via its own manual charmap step).
console = Console(legacy_windows=False)

_STEP_LABELS = {
    "decompose": "Scomposizione del pensiero",
    "retrieve": "Retrieval multi-fonte (arXiv, PubMed, Semantic Scholar, OpenAlex)",
    "citation_graph": "Espansione citation graph",
    "score": "Scoring e selezione (MMR)",
    "synthesize": "Sintesi del documento",
    "validate": "Validazione citazioni",
    "verify_claims": "Verifica claim <-> citazione",
    "save": "Salvataggio",
    "done": "Completato",
}


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_time=False, show_path=False)],
        force=True,
    )


def _estimate_calls_note(config: RunConfig) -> str:
    """
    Rough LLM call-count estimate shown before a run starts. Not a token/cost
    estimate — topic breadth and provider pricing vary too much to hardcode
    that — but enough to set expectations for how many calls BYOK will be
    billed for on the user's own key.
    """
    n_subtopics_guess = 5  # decompose_thought typically returns 4-6 subtopics
    calls = 1  # decompose
    if config.hierarchical_synthesis:
        calls += 1 + n_subtopics_guess  # outline + ~1 call per section
        if config.enable_reflection:
            calls += n_subtopics_guess
    else:
        calls += 1
    if config.enable_claim_verification:
        calls += 3 * n_subtopics_guess  # ~1 call per (paragraph, citation) pair, roughly
    return (
        f"Stima approssimativa: ~{calls} chiamate al modello '{config.model}' "
        f"(più eventuali retry/query-rewrite). La spesa è a tuo carico, sulla tua chiave."
    )


def _non_none(**kwargs) -> dict:
    return {k: v for k, v in kwargs.items() if v is not None and v is not False}


def _truncate(text: str, width: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


_SOURCE_ICON = {
    "arxiv": "arXiv",
    "pubmed": "PubMed",
    "semantic_scholar": "S2",
    "openalex": "OpenAlex",
}


class _ActivityFeed:
    """
    Live-updating "what's happening right now" feed — the query/source/result
    stream and rate-limit countdown that make a CLI research run feel like a
    Perplexity/Gemini deep-research chat instead of a silent spinner.

    Rendered via `__rich_console__` on `_LiveView` below, which Rich's Live
    re-invokes on every auto-refresh tick — so the countdown line recomputes
    its remaining seconds each tick with no extra timer thread required.
    """

    def __init__(self, maxlen: int = 14):
        self._lines: deque[tuple[str, str, str]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._countdown_until: Optional[float] = None
        self._countdown_label = ""

    def add(self, line: str, style: str = "") -> None:
        with self._lock:
            self._lines.append((datetime.now().strftime("%H:%M:%S"), line, style))

    def start_countdown(self, seconds: float, label: str) -> None:
        with self._lock:
            self._countdown_until = time.monotonic() + seconds
            self._countdown_label = label

    def clear_countdown(self) -> None:
        with self._lock:
            self._countdown_until = None

    def on_event(self, data: dict) -> None:
        etype = data.get("type")
        source = _SOURCE_ICON.get(data.get("source", ""), data.get("source", ""))
        query = _truncate(data.get("query", ""))
        if etype == "query":
            self.add(f"🔎 {source}: \"{query}\"")
        elif etype == "result":
            n = data.get("count", 0)
            self.add(f"  ✓ {source}: {n} risultat{'o' if n == 1 else 'i'} — \"{query}\"", "green")
        elif etype == "error":
            self.add(f"  ✗ {source}: errore su \"{query}\" — {_truncate(str(data.get('error', '')), 50)}", "red")
        elif etype == "retry_wait":
            self.start_countdown(
                data["seconds"],
                f"⏳ {data['pending']} query rate-limited, nuovo tentativo (round {data['attempt']})",
            )
        elif etype == "retry_gave_up":
            self.clear_countdown()
            self.add(f"⚠ {data['pending']} query non recuperate dopo i retry di rate-limit", "yellow")

    def render(self) -> Table:
        table = Table.grid(padding=(0, 1))
        table.add_column(style="dim", width=8)
        table.add_column()
        with self._lock:
            lines = list(self._lines)
            countdown_until = self._countdown_until
            countdown_label = self._countdown_label
        if not lines and countdown_until is None:
            table.add_row("", Text("in attesa dei primi risultati…", style="dim italic"))
        for ts, line, style in lines:
            table.add_row(ts, Text(line, style=style) if style else line)
        if countdown_until is not None:
            remaining = max(0.0, countdown_until - time.monotonic())
            table.add_row("", Text(f"{countdown_label} — {remaining:0.0f}s", style="bold yellow"))
        return table


class _LiveView:
    """Combines the step progress bar with the activity feed into one Live-rendered block."""

    def __init__(self, progress: Progress, feed: _ActivityFeed):
        self.progress = progress
        self.feed = feed

    def __rich_console__(self, console, options):
        yield self.progress
        yield Panel(self.feed.render(), title="[bold]Attività[/bold]", border_style="dim", padding=(0, 1))


def cmd_run(args: argparse.Namespace) -> int:
    overrides = _non_none(
        model=args.model,
        fallback_model=args.fallback_model,
        api_key=args.api_key,
        lang=args.lang,
        pubmed_email=args.pubmed_email,
        output_dir=args.output_dir,
        llm_timeout=args.llm_timeout,
    )
    if args.no_hierarchical:
        overrides["hierarchical_synthesis"] = False
    if args.reflect:
        overrides["enable_reflection"] = True
    if args.no_citation_graph:
        overrides["enable_citation_graph"] = False
    if args.no_mmr:
        overrides["enable_mmr"] = False
    if args.no_validate:
        overrides["enable_citation_validation"] = False
    if args.no_query_rewrite:
        overrides["enable_query_rewrite"] = False
    if args.verify_claims:
        overrides["enable_claim_verification"] = True

    config = load_config(overrides)

    thought = " ".join(args.thought) if args.thought else ""
    if not thought:
        console.print("[bold]Inserisci il pensiero da espandere[/bold] (INVIO x2 per confermare):")
        lines = []
        while True:
            line = input()
            if line == "":
                break
            lines.append(line)
        thought = " ".join(lines)
    if not thought.strip():
        console.print("[red]Errore:[/red] nessun input fornito.")
        return 1

    console.print(f"[dim]{_estimate_calls_note(config)}[/dim]")
    if not args.yes:
        answer = console.input("Procedere? [Y/n] ").strip().lower()
        if answer not in ("", "y", "yes"):
            console.print("Annullato.")
            return 1

    progress = Progress(
        SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(), console=console,
    )
    task_id = progress.add_task(_STEP_LABELS["decompose"], total=None)
    feed = _ActivityFeed()

    def on_progress(step: str, data: dict) -> None:
        if not data:
            # plain step transition (no activity payload)
            progress.update(task_id, description=_STEP_LABELS.get(step, step))
            feed.add(f"▶ {_STEP_LABELS.get(step, step)}", "bold cyan")
            return
        feed.on_event(data)

    with Live(_LiveView(progress, feed), console=console, refresh_per_second=4, transient=False):
        try:
            output_path = run_pipeline(thought, config, on_progress=on_progress)
        except SystemExit as e:
            console.print(f"\n[red]{e}[/red]")
            return 1

    console.print(f"\n[green]✓[/green] Documento generato: {output_path}")
    console.print(f"  Aprilo con: code {output_path}")
    return 0


def cmd_expand(args: argparse.Namespace) -> int:
    overrides = _non_none(
        model=args.model, api_key=args.api_key, lang=args.lang, pubmed_email=args.pubmed_email,
    )
    config = load_config(overrides)
    expansion_config = ExpansionConfig(
        top_k_per_section=args.top_k,
        enable_reflection=args.reflect,
        diff_mode=args.diff,
        enable_references_fetch=not args.no_references,
    )
    try:
        output_path = run_expansion_pipeline(Path(args.synthesis), config, expansion_config)
    except SystemExit as e:
        console.print(f"[red]{e}[/red]")
        return 1
    console.print(f"\n[green]✓[/green] Sintesi espansa generata: {output_path}")
    console.print(f"  Aprila con: code {output_path}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    synthesis_path = Path(args.run)
    if synthesis_path.is_dir():
        synthesis_path = synthesis_path / "synthesis.md"
    if not synthesis_path.exists():
        console.print(f"[red]Errore:[/red] file non trovato: {synthesis_path}")
        return 1

    if not args.bibtex and not args.docx:
        console.print("Specifica almeno un formato: --bibtex e/o --docx")
        return 1

    run_dir = synthesis_path.parent
    synthesis_text = synthesis_path.read_text(encoding="utf-8")

    papers: list[dict] = []
    papers_path = run_dir / "papers_all.json"
    if papers_path.exists():
        import json
        papers = json.loads(papers_path.read_text(encoding="utf-8"))

    if args.bibtex:
        bib_content = to_bibtex(synthesis_text, papers)
        bib_path = run_dir / "references.bib"
        bib_path.write_text(bib_content, encoding="utf-8")
        console.print(f"[green]OK[/green] BibTeX: {bib_path}")

    if args.docx:
        title = synthesis_text.split("\n", 1)[0].lstrip("# ").strip()
        docx_path = run_dir / "synthesis.docx"
        try:
            to_docx(synthesis_text, docx_path, title=title)
        except ImportError:
            console.print('[red]Errore:[/red] python-docx non installato. Esegui: pip install "researcher[export]"')
            return 1
        console.print(f"[green]OK[/green] DOCX: {docx_path}")

    return 0


def cmd_list(args: argparse.Namespace) -> int:
    config = load_config(_non_none(output_dir=args.output_dir))
    runs = list_runs(config.output_dir)
    if not runs:
        console.print("Nessuna run trovata.")
        return 0
    table = Table()
    table.add_column("Run ID")
    table.add_column("Topic")
    table.add_column("Paper", justify="right")
    table.add_column("Token", justify="right")
    table.add_column("Tempo", justify="right")
    for r in runs:
        stats = r.get("llm_stats", {})
        table.add_row(
            r["run_id"], str(r["topic"])[:60], str(r["papers_count"]),
            f"{stats.get('total_tokens', 0):,}", f"{stats.get('wall_seconds', 0):.0f}s",
        )
    console.print(table)
    return 0


def cmd_config_init(args: argparse.Namespace) -> int:
    init_config_interactive(print_fn=console.print)
    return 0


def cmd_config_test_key(args: argparse.Namespace) -> int:
    overrides = _non_none(model=args.model, api_key=args.api_key)
    config = load_config(overrides)
    try:
        api_key = require_api_key(config)
    except SystemExit as e:
        console.print(f"[red]{e}[/red]")
        return 1
    result = test_key(config.model, api_key, base_url=config.base_url or None)
    if result["ok"]:
        console.print(f"[green]✓[/green] {result['model']} risponde in {result['latency_s']}s")
        return 0
    console.print(f"[red]✗[/red] {result['model']}: {result['error']}")
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="researcher", description="Pipeline deterministica di ricerca scientifica (BYOK)."
    )
    parser.add_argument("--version", action="version", version=f"researcher {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="Log dettagliati.")
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="Esegue una nuova ricerca.")
    p_run.add_argument("thought", nargs="*", help="Il pensiero da espandere (interattivo se omesso).")
    p_run.add_argument("--model", default=None, help="provider://model, es. github://gpt-4o, openai://gpt-4o, anthropic://claude-sonnet-5")
    p_run.add_argument("--fallback-model", default=None)
    p_run.add_argument(
        "--api-key", default=None,
        help="BYOK: la tua chiave per il provider scelto (altrimenti da env var).",
    )
    p_run.add_argument("--lang", choices=["it", "en"], default=None)
    p_run.add_argument("--pubmed-email", default=None)
    p_run.add_argument("--output-dir", default=None)
    p_run.add_argument(
        "--llm-timeout", type=float, default=None,
        help="Timeout in secondi per chiamata LLM (default 120; alza per endpoint locali lenti come LM Studio/Ollama)",
    )
    p_run.add_argument(
        "--reflect", action="store_true",
        help="Self-reflection LLM su ogni sezione (raddoppia le chiamate).",
    )
    p_run.add_argument(
        "--no-hierarchical", action="store_true",
        help="Sintesi flat (1 chiamata) invece di outline+sezioni.",
    )
    p_run.add_argument("--no-citation-graph", action="store_true")
    p_run.add_argument("--no-mmr", action="store_true")
    p_run.add_argument("--no-validate", action="store_true")
    p_run.add_argument("--no-query-rewrite", action="store_true")
    p_run.add_argument(
        "--verify-claims", action="store_true",
        help="Verifica che ogni claim citato sia supportato dall'abstract (1 chiamata LLM in piu' per citazione).",
    )
    p_run.add_argument("-y", "--yes", action="store_true", help="Salta la conferma pre-run.")
    p_run.set_defaults(func=cmd_run)

    p_expand = sub.add_parser("expand", help="Espande una synthesis.md esistente con paper correlati.")
    p_expand.add_argument("synthesis", help="Path a runs/<timestamp>/synthesis.md")
    p_expand.add_argument("--top-k", type=int, default=5)
    p_expand.add_argument("--reflect", action="store_true")
    p_expand.add_argument(
        "--diff", action="store_true",
        help="Genera solo i nuovi paragrafi (~50%% meno token di output).",
    )
    p_expand.add_argument("--no-references", action="store_true")
    p_expand.add_argument("--model", default=None)
    p_expand.add_argument("--api-key", default=None)
    p_expand.add_argument("--lang", choices=["it", "en"], default=None)
    p_expand.add_argument("--pubmed-email", default=None)
    p_expand.set_defaults(func=cmd_expand)

    p_export = sub.add_parser("export", help="Esporta una synthesis.md in BibTeX e/o DOCX.")
    p_export.add_argument("run", help="Path a runs/<timestamp>/ oppure direttamente a synthesis.md")
    p_export.add_argument("--bibtex", action="store_true", help="Genera references.bib")
    p_export.add_argument("--docx", action="store_true", help="Genera synthesis.docx (richiede researcher[export])")
    p_export.set_defaults(func=cmd_export)

    p_list = sub.add_parser("list", help="Elenca le run esistenti con statistiche.")
    p_list.add_argument("--output-dir", default=None)
    p_list.set_defaults(func=cmd_list)

    p_config = sub.add_parser("config", help="Gestione configurazione.")
    config_sub = p_config.add_subparsers(dest="config_command")
    p_config_init = config_sub.add_parser("init", help="Wizard di configurazione iniziale (non chiede mai la API key).")
    p_config_init.set_defaults(func=cmd_config_init)
    p_config_test = config_sub.add_parser("test-key", help="Verifica una API key con una chiamata di prova da 1 token.")
    p_config_test.add_argument("--model", default=None)
    p_config_test.add_argument("--api-key", default=None)
    p_config_test.set_defaults(func=cmd_config_test_key)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(getattr(args, "verbose", False))

    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    if args.command == "config" and not getattr(args, "config_command", None):
        parser.parse_args(["config", "--help"])  # argparse prints help and exits(0)
        return 0

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
