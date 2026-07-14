"""
Thread-safe request pacing shared across concurrent retrieval workers.

`retrieve_all_sources` runs up to 4 subtopics in parallel, each spawning up to
4 per-source workers — so without a *global* pacer, up to 4 threads can hit
e.g. PubMed simultaneously, each only sleeping locally after its own request.
That's what was producing the wall of 429s: local sleeps don't coordinate
across threads. A single shared `RateLimiter` per source schedules a strict
minimum interval between requests no matter which thread is calling.
"""
from __future__ import annotations

import threading
import time


class RateLimiter:
    """Schedules a minimum interval between requests, shared across all threads."""

    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def wait(self) -> None:
        """Blocks the calling thread until its turn in the shared schedule."""
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_slot)
            self._next_slot = start + self.min_interval
        delay = start - now
        if delay > 0:
            time.sleep(delay)

    def set_min_interval(self, min_interval: float) -> None:
        with self._lock:
            self.min_interval = min_interval


# One shared limiter per source, tuned to that API's public rate-limit policy.
# Values are deliberately conservative (favor "no 429" over max throughput) —
# a query paced 1s slower is far cheaper than one silently dropped.
SEMANTIC_SCHOLAR = RateLimiter(1.05)  # ~100 req/min unauthenticated
PUBMED = RateLimiter(0.34)            # NCBI: 3 req/s without a key
OPENALEX = RateLimiter(0.15)          # generous polite-pool limit
ARXIV = RateLimiter(1.0)              # arXiv asks for >=1 request per 3s; paced per-query below


def tune_pubmed(has_api_key: bool) -> None:
    PUBMED.set_min_interval(0.11 if has_api_key else 0.34)  # 10 req/s with a key


def tune_semantic_scholar(has_api_key: bool) -> None:
    SEMANTIC_SCHOLAR.set_min_interval(0.15 if has_api_key else 1.05)
