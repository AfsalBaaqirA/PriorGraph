"""Persistence: LLM cache, document summaries, relevance, runs.

Privacy rules baked in: user runs store only a SHA-256 hash of the idea text
(never the raw text), a random ``run_token`` for shareable ``?run=`` links, and
an expiry timestamp after which rows are purged. See architecture.md §12/§15.

Backend selection:
  * explicit ``path`` argument, or no ``DATABASE_URL`` env var -> SQLite (WAL)
    under ``data/app.db`` (local dev + tests, unchanged behaviour);
  * ``DATABASE_URL=postgresql://...`` -> Postgres via ``psycopg`` (hosted free
    tier such as Neon/Supabase) so runs and caches survive backend restarts.
"""
import json
import os
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.config import CFG, load_env_file

SQLITE_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA busy_timeout=5000;
CREATE TABLE IF NOT EXISTS llm_cache (
  key TEXT PRIMARY KEY, model TEXT, provider TEXT, response TEXT,
  prompt_tokens INTEGER, output_tokens INTEGER, latency_ms INTEGER,
  created_at TEXT);
CREATE TABLE IF NOT EXISTS llm_calls (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT,
  key TEXT, provider TEXT, model TEXT, tier TEXT, outcome TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS api_cache (
  key TEXT PRIMARY KEY, url TEXT, response TEXT,
  created_at TEXT);
CREATE TABLE IF NOT EXISTS summary_cache (
  doc_id TEXT, model TEXT, prompt_version TEXT, summary TEXT,
  created_at TEXT,
  PRIMARY KEY (doc_id, model, prompt_version));
CREATE TABLE IF NOT EXISTS relevance_cache (
  idea_hash TEXT, doc_id TEXT, model TEXT, prompt_version TEXT,
  markdown TEXT, quotes_json TEXT,
  created_at TEXT,
  PRIMARY KEY (idea_hash, doc_id, model, prompt_version));
CREATE TABLE IF NOT EXISTS runs (
  run_token TEXT PRIMARY KEY, idea_hash TEXT,
  created_at TEXT, expires_at TEXT, results_json TEXT);
"""

PG_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS llm_cache (
  key TEXT PRIMARY KEY, model TEXT, provider TEXT, response TEXT,
  prompt_tokens INTEGER, output_tokens INTEGER, latency_ms INTEGER,
  created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS llm_calls (
  id BIGSERIAL PRIMARY KEY, ts TEXT,
  key TEXT, provider TEXT, model TEXT, tier TEXT, outcome TEXT, detail TEXT)""",
    """CREATE TABLE IF NOT EXISTS api_cache (
  key TEXT PRIMARY KEY, url TEXT, response TEXT, created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS summary_cache (
  doc_id TEXT, model TEXT, prompt_version TEXT, summary TEXT, created_at TEXT,
  PRIMARY KEY (doc_id, model, prompt_version))""",
    """CREATE TABLE IF NOT EXISTS relevance_cache (
  idea_hash TEXT, doc_id TEXT, model TEXT, prompt_version TEXT,
  markdown TEXT, quotes_json TEXT, created_at TEXT,
  PRIMARY KEY (idea_hash, doc_id, model, prompt_version))""",
    """CREATE TABLE IF NOT EXISTS runs (
  run_token TEXT PRIMARY KEY, idea_hash TEXT,
  created_at TEXT, expires_at TEXT, results_json TEXT)""",
)

_pg_ready: set[str] = set()
_pg_guard = threading.Lock()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _database_url() -> str:
    load_env_file()
    return (os.environ.get("DATABASE_URL") or "").strip()


def _connect_pg(dsn: str):
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:  # pragma: no cover - dependency present via requirements
        raise RuntimeError("DATABASE_URL is set but psycopg is not installed") from exc
    # prepare_threshold=None keeps compatibility with transaction poolers
    # (Supabase pooler, Neon pooled endpoint, PgBouncer).
    conn = psycopg.connect(dsn, row_factory=dict_row, prepare_threshold=None)
    if dsn not in _pg_ready:
        with _pg_guard:
            if dsn not in _pg_ready:
                try:
                    for stmt in PG_SCHEMA:
                        conn.execute(stmt)
                    conn.commit()
                except Exception:
                    conn.close()
                    raise
                _pg_ready.add(dsn)
    return conn


def _connect_sqlite(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SQLITE_SCHEMA)
    conn.commit()
    return conn


def connect_db(path: Path | None = None):
    """Return a DB connection: SQLite by default, Postgres when configured."""
    if path is None:
        dsn = _database_url()
        if dsn:
            return _connect_pg(dsn)
    return _connect_sqlite(Path(path) if path else CFG.db_path)


def _is_pg(conn) -> bool:
    return not isinstance(conn, sqlite3.Connection)


def _exec(conn, sql: str, params: tuple = ()):
    if _is_pg(conn):
        sql = sql.replace("?", "%s")
    return conn.execute(sql, params)


# --- generic LLM cache -------------------------------------------------------

def get_llm_cache(conn, key: str) -> str | None:
    row = _exec(conn, "SELECT response FROM llm_cache WHERE key=?", (key,)).fetchone()
    return row["response"] if row else None


def set_llm_cache(conn, key: str, model: str, provider: str, response: str) -> None:
    _exec(
        conn,
        "INSERT INTO llm_cache (key, model, provider, response, created_at) "
        "VALUES (?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET "
        "model=excluded.model, provider=excluded.provider, "
        "response=excluded.response, created_at=excluded.created_at",
        (key, model, provider, response, _now().isoformat()))
    conn.commit()


def log_llm_call(conn, key: str, provider: str, model: str,
                 tier: str, outcome: str, detail: str = "") -> None:
    _exec(
        conn,
        "INSERT INTO llm_calls (ts, key, provider, model, tier, outcome, detail) "
        "VALUES (?,?,?,?,?,?,?)",
        (_now().isoformat(), key, provider, model, tier, outcome, detail[:300]))
    conn.commit()


# --- document summaries: GLOBAL cache, keyed by document (never by user) -----

def get_summary(conn, doc_id: str, prompt_version: str) -> dict | None:
    row = _exec(
        conn,
        "SELECT doc_id, model, prompt_version, summary, created_at FROM summary_cache "
        "WHERE doc_id=? AND prompt_version=? ORDER BY created_at DESC LIMIT 1",
        (doc_id, prompt_version)).fetchone()
    return dict(row) if row else None


def set_summary(conn, doc_id: str, model: str,
                prompt_version: str, summary: str) -> None:
    _exec(
        conn,
        "INSERT INTO summary_cache (doc_id, model, prompt_version, summary, created_at) "
        "VALUES (?,?,?,?,?) ON CONFLICT(doc_id, model, prompt_version) DO UPDATE SET "
        "summary=excluded.summary, created_at=excluded.created_at",
        (doc_id, model, prompt_version, summary, _now().isoformat()))
    conn.commit()


# --- personal relevance: keyed by idea hash + document -----------------------

def get_relevance(conn, idea_hash: str, doc_id: str,
                  prompt_version: str) -> dict | None:
    row = _exec(
        conn,
        "SELECT idea_hash, doc_id, model, prompt_version, markdown, quotes_json, created_at "
        "FROM relevance_cache WHERE idea_hash=? AND doc_id=? AND prompt_version=? "
        "ORDER BY created_at DESC LIMIT 1",
        (idea_hash, doc_id, prompt_version)).fetchone()
    if not row:
        return None
    out = dict(row)
    out["quotes"] = json.loads(out.pop("quotes_json") or "[]")
    return out


def set_relevance(conn, idea_hash: str, doc_id: str, model: str,
                  prompt_version: str, markdown: str, quotes: list[str]) -> None:
    _exec(
        conn,
        "INSERT INTO relevance_cache "
        "(idea_hash, doc_id, model, prompt_version, markdown, quotes_json, created_at) "
        "VALUES (?,?,?,?,?,?,?) "
        "ON CONFLICT(idea_hash, doc_id, model, prompt_version) DO UPDATE SET "
        "markdown=excluded.markdown, quotes_json=excluded.quotes_json, "
        "created_at=excluded.created_at",
        (idea_hash, doc_id, model, prompt_version, markdown,
         json.dumps(quotes), _now().isoformat()))
    conn.commit()


# --- runs: idea hashed, token-addressed, expiring ----------------------------

def create_run(conn, run_token: str, idea_hash: str,
               results: list[dict], retention_days: int = 30) -> str:
    now = _now()
    expires = (now + timedelta(days=retention_days)).isoformat()
    _exec(
        conn,
        "INSERT INTO runs (run_token, idea_hash, created_at, expires_at, results_json) "
        "VALUES (?,?,?,?,?) ON CONFLICT(run_token) DO UPDATE SET "
        "idea_hash=excluded.idea_hash, created_at=excluded.created_at, "
        "expires_at=excluded.expires_at, results_json=excluded.results_json",
        (run_token, idea_hash, now.isoformat(), expires, json.dumps(results)))
    conn.commit()
    return run_token


def get_run(conn, run_token: str) -> dict | None:
    purge_expired_runs(conn)
    row = _exec(
        conn,
        "SELECT run_token, idea_hash, created_at, expires_at, results_json FROM runs "
        "WHERE run_token=?", (run_token,)).fetchone()
    if not row:
        return None
    out = dict(row)
    out["results"] = json.loads(out.pop("results_json") or "[]")
    return out


def purge_expired_runs(conn) -> int:
    cur = _exec(conn, "DELETE FROM runs WHERE expires_at < ?", (_now().isoformat(),))
    conn.commit()
    return cur.rowcount
