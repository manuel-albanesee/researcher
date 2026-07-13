"""
SQLite-backed cache for external API responses.

The original pipeline opened a brand-new sqlite3 connection on every single
cache read/write and never closed any of them — harmless for a short CLI
run, but it leaks file handles fast under the ThreadPoolExecutor-based
retrieval (dozens of connections opened per run) and is a non-starter for a
long-lived server process. `Cache` keeps one connection per thread instead,
reused across calls, explicitly closeable via `close()`.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional


class Cache:
    """Thread-local SQLite cache. One instance is safe to share across threads."""

    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        self._local = threading.local()

    def _connection(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.db_path, timeout=30)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_cache (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    created_at TEXT
                )
                """
            )
            conn.commit()
            self._local.conn = conn
        return conn

    def get(self, key: str, ttl_days: Optional[int] = None) -> Optional[str]:
        """Reads from cache. If ttl_days is set and > 0, entries older than that expire."""
        conn = self._connection()
        if ttl_days and ttl_days > 0:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=ttl_days)).isoformat()
            row = conn.execute(
                "SELECT value FROM api_cache WHERE key=? AND created_at > ?", (key, cutoff)
            ).fetchone()
        else:
            row = conn.execute("SELECT value FROM api_cache WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set(self, key: str, value: str) -> None:
        conn = self._connection()
        conn.execute(
            "INSERT OR REPLACE INTO api_cache (key, value, created_at) VALUES (?,?,?)",
            (key, value, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()

    def close(self) -> None:
        """Closes this thread's connection, if any. Call once per thread at shutdown."""
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None


def cache_key(*args) -> str:
    return hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()
