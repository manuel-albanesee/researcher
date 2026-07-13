"""Unit tests for researcher.config — precedence, redaction, BYOK key resolution."""
from __future__ import annotations

import pytest

from researcher.config import (
    RunConfig,
    load_config,
    require_api_key,
    require_pubmed_email,
    resolve_api_key,
    write_config_file,
)


def test_default_config_has_no_secrets():
    config = RunConfig()
    assert config.api_key == ""
    assert config.pubmed_email == ""


def test_load_config_precedence_cli_over_env_over_file(tmp_path, monkeypatch):
    config_path = tmp_path / "config.toml"
    write_config_file({"model": "from-file://model", "lang": "it"}, path=config_path)

    monkeypatch.setenv("RESEARCHER_MODEL", "from-env://model")
    monkeypatch.delenv("RESEARCHER_LANG", raising=False)

    # env wins over file when no CLI override is given
    config = load_config(config_path=config_path)
    assert config.model == "from-env://model"
    assert config.lang == "it"  # only set in file

    # explicit override wins over both env and file
    config = load_config(overrides={"model": "from-cli://model"}, config_path=config_path)
    assert config.model == "from-cli://model"


def test_load_config_falls_back_to_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("RESEARCHER_MODEL", raising=False)
    config = load_config(config_path=tmp_path / "nonexistent.toml")
    assert config.model == RunConfig().model


def test_redacted_masks_secret_looking_fields():
    config = RunConfig(pubmed_email="me@example.com", semantic_scholar_api_key="secret123", model="github://gpt-4o")
    redacted = config.redacted()
    assert redacted["pubmed_email"] != "me@example.com"
    assert "REDACTED" in redacted["pubmed_email"]
    assert "REDACTED" in redacted["semantic_scholar_api_key"]
    assert redacted["model"] == "github://gpt-4o"  # not a secret-looking field


def test_redacted_leaves_empty_secrets_untouched():
    config = RunConfig()
    redacted = config.redacted()
    assert redacted["pubmed_email"] == ""


def test_provider_property_parses_model_spec():
    assert RunConfig(model="anthropic://claude-sonnet-5").provider == "anthropic"


def test_resolve_api_key_explicit_wins(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    assert resolve_api_key("openai", explicit="from-explicit") == "from-explicit"


def test_resolve_api_key_falls_back_to_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-env")
    assert resolve_api_key("anthropic", explicit="") == "from-env"


def test_resolve_api_key_ollama_needs_none():
    assert resolve_api_key("ollama", explicit="") == ""


def test_require_pubmed_email_raises_when_missing():
    with pytest.raises(SystemExit):
        require_pubmed_email(RunConfig(pubmed_email=""))


def test_require_pubmed_email_passes_when_set():
    require_pubmed_email(RunConfig(pubmed_email="me@example.com"))  # should not raise


def test_require_api_key_raises_when_missing(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        require_api_key(RunConfig(model="github://gpt-4o", api_key=""))


def test_require_api_key_resolves_from_env(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "tok123")
    assert require_api_key(RunConfig(model="github://gpt-4o", api_key="")) == "tok123"


def test_require_api_key_ollama_never_raises():
    assert require_api_key(RunConfig(model="ollama://llama3", api_key="")) == ""
