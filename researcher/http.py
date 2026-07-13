"""Shared HTTP helper with retry-with-backoff on transient errors (429, 5xx)."""
from __future__ import annotations

import requests
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential


def _is_retryable_http(exc: BaseException) -> bool:
    if isinstance(exc, requests.HTTPError):
        return exc.response is not None and exc.response.status_code in (429, 500, 502, 503, 504)
    return False


@retry(
    retry=retry_if_exception(_is_retryable_http),
    wait=wait_exponential(multiplier=1, min=2, max=60),
    stop=stop_after_attempt(4),
    reraise=True,
)
def http_get(url: str, **kwargs) -> requests.Response:
    """requests.get with automatic retry on transient errors (429, 5xx)."""
    resp = requests.get(url, **kwargs)
    resp.raise_for_status()
    return resp
