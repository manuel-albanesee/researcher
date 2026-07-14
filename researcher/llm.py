"""
LLM provider abstraction — the technical prerequisite for BYOK.

The pipeline never hardcodes or defaults an API key: the caller (CLI today,
a SaaS request handler tomorrow) always supplies provider + model + key
explicitly, resolved from CLI flags / env vars / config file (see
`researcher.config`). This module only knows how to *talk* to a provider,
not how to obtain its credentials — that separation is what makes "bring
your own key" possible without the key ever needing to be known in advance.

Model spec format: "<provider>://<model>", e.g.:
  openai://gpt-4o
  github://gpt-4o                (GitHub Models — OpenAI-compatible, free tier)
  anthropic://claude-sonnet-5
  ollama://llama3                (local, no key required)
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

#: GitHub Models moved off models.inference.ai.azure.com (being deprecated)
#: onto this endpoint — see https://docs.github.com/en/rest/models/inference
GITHUB_MODELS_BASE_URL = "https://models.github.ai/inference"

#: providers whose SDK/wire format is OpenAI-compatible, and their default base_url
#: (None = let the SDK use its own default, i.e. api.openai.com)
_OPENAI_COMPATIBLE_BASE_URLS = {
    "openai": None,
    "github": GITHUB_MODELS_BASE_URL,
    "ollama": "http://localhost:11434/v1",
}

SUPPORTED_PROVIDERS = tuple(_OPENAI_COMPATIBLE_BASE_URLS) + ("anthropic",)


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str

    @classmethod
    def parse(cls, spec: str) -> "ModelSpec":
        if "://" not in spec:
            raise ValueError(
                f"Model spec non valido: '{spec}'. Formato atteso: 'provider://model' "
                f"(es. openai://gpt-4o, anthropic://claude-sonnet-5, github://gpt-4o, ollama://llama3)."
            )
        provider, model = spec.split("://", 1)
        provider = provider.strip().lower()
        if provider not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Provider sconosciuto: '{provider}'. Supportati: {', '.join(SUPPORTED_PROVIDERS)}."
            )
        return cls(provider=provider, model=model.strip())

    def __str__(self) -> str:
        return f"{self.provider}://{self.model}"


class LLMStats:
    """Tracker delle chiamate LLM (calls, token in/out, tempo cumulativo) per una run."""

    def __init__(self):
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_seconds = 0.0
        self.start_ts: Optional[float] = None

    def start_run(self):
        self.start_ts = time.time()
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_seconds = 0.0

    def track(self, prompt_tokens: int, completion_tokens: int, elapsed: float):
        self.calls += 1
        self.total_seconds += elapsed
        self.prompt_tokens += prompt_tokens or 0
        self.completion_tokens += completion_tokens or 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def wall_seconds(self) -> float:
        return time.time() - self.start_ts if self.start_ts else 0.0

    def summary_md(self, model: str) -> str:
        return (
            f"- **Modello LLM**: `{model}`\n"
            f"- **Chiamate LLM**: {self.calls}\n"
            f"- **Token totali**: {self.total_tokens:,} "
            f"(prompt: {self.prompt_tokens:,}, completion: {self.completion_tokens:,})\n"
            f"- **Tempo LLM**: {self.total_seconds:.1f}s\n"
            f"- **Tempo totale run**: {self.wall_seconds:.1f}s"
        )

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "llm_seconds": round(self.total_seconds, 2),
            "wall_seconds": round(self.wall_seconds, 2),
        }


class LLMClient:
    """
    Provider-agnostic chat client. Wraps OpenAI-compatible endpoints (OpenAI,
    GitHub Models, Ollama) and Anthropic behind one `.chat()` method, with
    automatic fallback to a secondary model on rate-limit errors.
    """

    def __init__(
        self,
        spec: str | ModelSpec,
        api_key: str = "",
        *,
        base_url: Optional[str] = None,
        fallback_spec: Optional[str | ModelSpec] = None,
        stats: Optional[LLMStats] = None,
        timeout: Optional[float] = 120.0,
    ):
        self.spec = ModelSpec.parse(spec) if isinstance(spec, str) else spec
        self.api_key = api_key
        self.stats = stats if stats is not None else LLMStats()
        self.timeout = timeout

        self._client = self._build_client(self.spec, api_key, base_url, timeout)

        self.fallback_spec = (
            ModelSpec.parse(fallback_spec) if isinstance(fallback_spec, str) else fallback_spec
        )
        self._fallback_client = (
            self._build_client(self.fallback_spec, api_key, base_url, timeout)
            if self.fallback_spec is not None
            else None
        )

    @staticmethod
    def _build_client(spec: ModelSpec, api_key: str, base_url: Optional[str], timeout: Optional[float] = 120.0):
        if spec.provider == "anthropic":
            import anthropic
            return anthropic.Anthropic(api_key=api_key, timeout=timeout)

        from openai import OpenAI
        resolved_base = base_url or _OPENAI_COMPATIBLE_BASE_URLS[spec.provider]
        kwargs: dict = {"api_key": api_key or "not-needed", "timeout": timeout}
        if resolved_base:
            kwargs["base_url"] = resolved_base
        return OpenAI(**kwargs)

    def chat(self, *, system: str, user: str, max_tokens: int, temperature: float = 0) -> str:
        """Chat completion con fallback automatico sul modello di riserva in caso di 429."""
        attempts = [(self.spec, self._client)]
        if self._fallback_client is not None:
            attempts.append((self.fallback_spec, self._fallback_client))

        last_exc: Optional[Exception] = None
        for i, (spec, client) in enumerate(attempts):
            t0 = time.time()
            try:
                text, prompt_tok, completion_tok = self._call(
                    client, spec, system, user, max_tokens, temperature
                )
                self.stats.track(prompt_tok, completion_tok, time.time() - t0)
                return text
            except Exception as e:
                last_exc = e
                is_rate_limit = "429" in str(e) or "rate" in str(e).lower() or "too many" in str(e).lower()
                if is_rate_limit and i < len(attempts) - 1:
                    continue
                raise
        raise last_exc  # type: ignore[misc]

    @staticmethod
    def _call(client, spec: ModelSpec, system: str, user: str, max_tokens: int, temperature: float):
        if spec.provider == "anthropic":
            resp = client.messages.create(
                model=spec.model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            text = "".join(block.text for block in resp.content if block.type == "text")
            usage = resp.usage
            return text, usage.input_tokens, usage.output_tokens

        resp = client.chat.completions.create(
            model=spec.model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        usage = getattr(resp, "usage", None)
        prompt_tok = getattr(usage, "prompt_tokens", 0) or 0
        completion_tok = getattr(usage, "completion_tokens", 0) or 0
        return resp.choices[0].message.content, prompt_tok, completion_tok


def test_key(spec: str, api_key: str, *, base_url: Optional[str] = None) -> dict:
    """
    Verifica che una chiave funzioni con un provider/modello, con una chiamata da 1 token.
    Usato da `researcher config test-key`. Ritorna {ok, model, latency_s, error}.
    """
    client = LLMClient(spec, api_key, base_url=base_url)
    t0 = time.time()
    try:
        client.chat(system="Reply with OK.", user="ping", max_tokens=1, temperature=0)
        return {"ok": True, "model": str(client.spec), "latency_s": round(time.time() - t0, 2), "error": None}
    except Exception as e:
        return {"ok": False, "model": str(client.spec), "latency_s": round(time.time() - t0, 2), "error": str(e)}
