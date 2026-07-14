"""
Configuration loading, in order of precedence: CLI flags > environment
variables > config file (~/.config/researcher/config.toml) > defaults.

This replaces the original prototype's approach of "edit the CONFIG dict at
the top of research_pipeline.py" — the #1 UX complaint identified during the
product review. It's also the piece that makes BYOK possible: the API key
is *never* a dataclass default, only ever resolved from an explicit
override, an env var, or (for local CLI use) prompted interactively — never
written into the shared config file.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore


def _default_config_dir() -> Path:
    override = os.environ.get("RESEARCHER_CONFIG_DIR")
    if override:
        return Path(override)
    if os.name == "nt":
        return Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming"))) / "researcher"
    return Path.home() / ".config" / "researcher"


CONFIG_DIR = _default_config_dir()
CONFIG_FILE = CONFIG_DIR / "config.toml"

#: env var read for each provider's key when none is passed explicitly (BYOK resolution)
PROVIDER_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "github": "GITHUB_TOKEN",
    "ollama": None,  # local, no key needed
}


@dataclass
class RunConfig:
    """
    Configuration for a single pipeline run.

    Unlike the original module-level `CONFIG` dict, a `RunConfig` instance is
    built once per run and never mutated afterwards. The original pipeline
    mutated `CONFIG["min_year"]` in place during its retry loop, which leaked
    the relaxed value into any *subsequent* run in the same process — the
    opposite of the determinism the project advertises.
    """

    # LLM — see researcher.llm for the "provider://model" spec format
    model: str = "github://gpt-4o"
    fallback_model: str = "github://gpt-4o-mini"
    api_key: str = ""
    base_url: str = ""
    #: seconds before an LLM call is aborted; local/custom endpoints (e.g. LM
    #: Studio, Ollama) can be much slower than hosted APIs on long completions
    llm_timeout: float = 120.0
    temperature: float = 0.0
    max_tokens_decompose: int = 1500
    max_tokens_synthesize: int = 4000
    lang: str = "en"

    # Retrieval
    max_results_per_source: int = 8
    min_total_papers: int = 10
    max_retry_cycles: int = 2

    # Scoring
    weight_citations: float = 0.4
    weight_recency: float = 0.2
    weight_semantic: float = 0.4
    min_year: int = 2015

    # Contact info required by academic APIs (NCBI policy, OpenAlex polite pool)
    pubmed_email: str = ""
    ncbi_api_key: str = ""
    semantic_scholar_api_key: str = ""
    openalex_email: str = ""

    # Embeddings (fixed model = deterministic scoring)
    embedding_model: str = "all-MiniLM-L6-v2"

    # Output
    output_dir: str = "./runs"
    cache_db: str = "./cache.db"

    # Synthesis mode
    hierarchical_synthesis: bool = True
    enable_reflection: bool = False
    max_tokens_outline: int = 1500
    max_tokens_section: int = 2500

    # Token budget (abstract truncation)
    abstract_chars_synthesis: int = 300
    abstract_chars_outline: int = 0
    abstract_chars_simple: int = 300

    # Advanced features
    cache_ttl_days: int = 30
    enable_citation_graph: bool = True
    citation_graph_max_papers: int = 8
    enable_mmr: bool = True
    mmr_lambda: float = 0.6
    mmr_top_k: int = 25
    enable_query_rewrite: bool = True
    min_papers_per_subtopic: int = 3
    enable_citation_validation: bool = True
    # Claim<->citation verification (see researcher.verification): one extra
    # LLM call per (paragraph, citation) pair, so opt-in rather than default-on.
    enable_claim_verification: bool = False
    claim_verification_max_tokens: int = 150

    def redacted(self) -> dict:
        """Safe-to-persist copy: masks any field whose name looks like a secret."""
        sensitive_markers = ("key", "email", "token", "secret")
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, str) and v and any(m in f.name.lower() for m in sensitive_markers):
                out[f.name] = f"***REDACTED({len(v)} chars)***"
            else:
                out[f.name] = v
        return out

    @property
    def provider(self) -> str:
        return self.model.split("://", 1)[0] if "://" in self.model else ""


#: maps RunConfig field name -> environment variable consulted at load time
_ENV_MAP = {
    "model": "RESEARCHER_MODEL",
    "fallback_model": "RESEARCHER_FALLBACK_MODEL",
    "api_key": "RESEARCHER_API_KEY",
    "base_url": "RESEARCHER_BASE_URL",
    "llm_timeout": "RESEARCHER_LLM_TIMEOUT",
    "lang": "RESEARCHER_LANG",
    "pubmed_email": "PUBMED_EMAIL",
    "ncbi_api_key": "NCBI_API_KEY",
    "semantic_scholar_api_key": "SEMANTIC_SCHOLAR_API_KEY",
    "openalex_email": "OPENALEX_EMAIL",
    "output_dir": "RESEARCHER_OUTPUT_DIR",
    "cache_db": "RESEARCHER_CACHE_DB",
}


def _coerce(default_value, raw: str):
    if isinstance(default_value, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default_value, int):
        return int(raw)
    if isinstance(default_value, float):
        return float(raw)
    return raw


def _load_toml(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


def load_config(overrides: Optional[dict] = None, config_path: Optional[Path] = None) -> RunConfig:
    """
    Builds a RunConfig with precedence: overrides (CLI flags) > env var >
    TOML config file > dataclass defaults.
    """
    defaults = RunConfig()
    file_values = _load_toml(config_path or CONFIG_FILE)
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}

    kwargs = {}
    for f in fields(defaults):
        if f.name in overrides:
            kwargs[f.name] = overrides[f.name]
        elif f.name in _ENV_MAP and os.environ.get(_ENV_MAP[f.name]):
            kwargs[f.name] = _coerce(getattr(defaults, f.name), os.environ[_ENV_MAP[f.name]])
        elif f.name in file_values:
            kwargs[f.name] = file_values[f.name]
    return RunConfig(**kwargs)


def resolve_api_key(provider: str, explicit: str = "") -> str:
    """BYOK key resolution: explicit value wins, else the provider's conventional env var."""
    if explicit:
        return explicit
    env_var = PROVIDER_KEY_ENV.get(provider)
    return os.environ.get(env_var, "") if env_var else ""


def require_pubmed_email(config: RunConfig) -> None:
    if not config.pubmed_email:
        raise SystemExit(
            "Errore: nessuna email PubMed configurata.\n"
            "NCBI (PubMed/Entrez) richiede un'email di contatto per le sue API pubbliche.\n"
            "Impostala con una di queste opzioni:\n"
            '  export PUBMED_EMAIL="tuo@email.com"          # bash/zsh\n'
            '  $env:PUBMED_EMAIL = "tuo@email.com"           # PowerShell\n'
            "  researcher config init                        # salva la preferenza su disco"
        )


def require_api_key(config: RunConfig) -> str:
    """Resolves and validates the API key for config.model's provider. Raises SystemExit if missing."""
    provider = config.provider
    key = resolve_api_key(provider, config.api_key)
    if not key and PROVIDER_KEY_ENV.get(provider) is not None:
        env_var = PROVIDER_KEY_ENV[provider]
        raise SystemExit(
            f"Errore: nessuna API key trovata per il provider '{provider}'.\n"
            f"Imposta la variabile d'ambiente {env_var}, oppure passa --api-key.\n"
            "La tua chiave non viene mai salvata su disco dal comando `run` (BYOK: la porti tu ad ogni run)."
        )
    return key


def _dump_toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    escaped = str(v).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def write_config_file(values: dict, path: Optional[Path] = None) -> Path:
    """
    Writes a flat TOML file with the given values. Deliberately used only for
    non-secret preferences (model, lang, pubmed_email, weights, ...) — API
    keys are intentionally never written here, only ever resolved from env
    vars or passed explicitly per run.
    """
    path = path or CONFIG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{k} = {_dump_toml_value(v)}" for k, v in values.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def init_config_interactive(input_fn=input, print_fn=print) -> Path:
    """
    Powers `researcher config init`: asks a handful of non-secret questions
    and persists them to CONFIG_FILE. Never asks for (or stores) an API key.
    """
    defaults = RunConfig()
    print_fn(f"Configurazione salvata in: {CONFIG_FILE}\n")

    model = input_fn(f"Modello LLM di default [{defaults.model}]: ").strip() or defaults.model
    lang = input_fn(f"Lingua output ('it' o 'en') [{defaults.lang}]: ").strip() or defaults.lang
    pubmed_email = input_fn("Email di contatto per PubMed/NCBI (richiesta dalla loro policy): ").strip()

    print_fn(
        "\nNota: la tua API key NON viene chiesta ne' salvata qui.\n"
        "Impostala come variabile d'ambiente in base al provider scelto "
        f"({', '.join(f'{p} -> {v}' for p, v in PROVIDER_KEY_ENV.items() if v)})."
    )

    values = {
        "model": model,
        "fallback_model": defaults.fallback_model,
        "lang": lang,
        "pubmed_email": pubmed_email,
    }
    values = {k: v for k, v in values.items() if v}
    path = write_config_file(values)
    print_fn(f"\nSalvato. Modifica manualmente {path} per gli altri parametri (pesi di scoring, ecc.).")
    return path
