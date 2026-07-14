"""Shared HTTP helper with retry-with-backoff on transient errors (429, 5xx)."""
from __future__ import annotations

import logging

import requests
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

log = logging.getLogger(__name__)


def _is_retryable_http(exc: BaseException) -> bool:
    if isinstance(exc, requests.HTTPError):
        return exc.response is not None and exc.response.status_code in (429, 500, 502, 503, 504)
    return isinstance(exc, (requests.ConnectionError, requests.Timeout))


def _wait_retry_after_or_exponential(retry_state):
    """Honors a 429's Retry-After header when the server sends one; else exponential backoff."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        retry_after = exc.response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(1.0, float(retry_after))
            except ValueError:
                pass
    return wait_exponential(multiplier=1, min=2, max=90)(retry_state)


def _log_before_sleep(retry_state) -> None:
    wait_s = retry_state.next_action.sleep if retry_state.next_action else 0
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    log.info(
        f"    ...rate-limited ({exc}), nuovo tentativo tra {wait_s:.0f}s "
        f"(#{retry_state.attempt_number})"
    )


@retry(
    retry=retry_if_exception(_is_retryable_http),
    wait=_wait_retry_after_or_exponential,
    stop=stop_after_attempt(6),
    before_sleep=_log_before_sleep,
    reraise=True,
)
def http_get(url: str, **kwargs) -> requests.Response:
    """requests.get with automatic retry on transient errors (429, 5xx), honoring Retry-After."""
    resp = requests.get(url, **kwargs)
    resp.raise_for_status()
    return resp
