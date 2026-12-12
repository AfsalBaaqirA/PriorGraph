"""SQLite persistence (WAL): LLM cache, document summaries, relevance, runs.

Privacy rules baked in: user runs store only a SHA-256 hash of the idea text
(never the raw text), a random ``run_token`` for shareable ``?run=`` links, and
an expiry timestamp after which rows are purged. See architecture.md §12/§15.
"""
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.config import CFG

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA busy_timeout=5000;
CREATE TABLE IF NOT EXISTS llm_cache (
  key TEXT PRIMARY KEY, model TEXT, provider TEXT, response TEXT,
  prompt_tokens INTEGER, output_tokens INTEGER, latency_ms INTEGER,
  created_at TEXT DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS llm_calls (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT DEFAULT (datetime('now')),
  key TEXT, provider TEXT, model TEXT, tier TEXT, outcome TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS api_cache (
  key TEXT PRIMARY KEY, url TEXT, response TEXT,
  created_at TEXT DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS summary_cache (
  doc_id TEXT, model TEXT, prompt_version TEXT, summary TEXT,
  created_at TEXT DEFAULT (datetime('now')),
  PRIMARY KEY (doc_id, model, prompt_version));
CREATE TABLE IF NOT EXISTS relevance_cache (
  idea_hash TEXT, doc_id TEXT, model TEXT, prompt_version TEXT,
  markdown TEXT, quotes_json TEXT,
  created_at TEXT DEFAULT (datetime('now')),
  PRIMARY KEY (idea_hash, doc_id, model, prompt_version));
CREATE TABLE IF NOT EXISTS runs (
  run_token TEXT PRIMARY KEY, idea_hash TEXT,
  created_at TEXT, expires_at TEXT, results_json TEXT);
"""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def connect_db(path: Path | None = None) -> sqlite3.Connection:
    db_path = Path(path) if path else CFG.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


# --- generic LLM cache -------------------------------------------------------

def get_llm_cache(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT response FROM llm_cache WHERE key=?", (key,)).fetchone()
    return row["response"] if row else None


def set_llm_cache(conn: sqlite3.Connection, key: str, model: str, provider: str,
                  response: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO llm_cache (key, model, provider, response) VALUES (?,?,?,?)",
        (key, model, provider, response))
    conn.commit()


def log_llm_call(conn: sqlite3.Connection, key: str, provider: str, model: str,
                 tier: str, outcome: str, detail: str = "") -> None:
    conn.execute(
        "INSERT INTO llm_calls (key, provider, model, tier, outcome, detail) VALUES (?,?,?,?,?,?)",
        (key, provider, model, tier, outcome, detail[:300]))
    conn.commit()


# --- document summaries: GLOBAL cache, keyed by document (never by user) -----

def get_summary(conn: sqlite3.Connection, doc_id: str, prompt_version: str) -> dict | None:
    row = conn.execute(
        "SELECT doc_id, model, prompt_version, summary, created_at FROM summary_cache "
        "WHERE doc_id=? AND prompt_version=? ORDER BY created_at DESC LIMIT 1",
        (doc_id, prompt_version)).fetchone()
    return dict(row) if row else None


def set_summary(conn: sqlite3.Connection, doc_id: str, model: str,
                prompt_version: str, summary: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO summary_cache (doc_id, model, prompt_version, summary) "
        "VALUES (?,?,?,?)", (doc_id, model, prompt_version, summary))
    conn.commit()


# --- personal relevance: keyed by idea hash + document -----------------------

def get_relevance(conn: sqlite3.Connection, idea_hash: str, doc_id: str,
                  prompt_version: str) -> dict | None:
    row = conn.execute(
        "SELECT idea_hash, doc_id, model, prompt_version, markdown, quotes_json, created_at "
        "FROM relevance_cache WHERE idea_hash=? AND doc_id=? AND prompt_version=? "
        "ORDER BY created_at DESC LIMIT 1",
        (idea_hash, doc_id, prompt_version)).fetchone()
    if not row:
        return None
    out = dict(row)
    out["quotes"] = json.loads(out.pop("quotes_json") or "[]")
    return out


def set_relevance(conn: sqlite3.Connection, idea_hash: str, doc_id: str, model: str,
                  prompt_version: str, markdown: str, quotes: list[str]) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO relevance_cache "
        "(idea_hash, doc_id, model, prompt_version, markdown, quotes_json) VALUES (?,?,?,?,?,?)",
        (idea_hash, doc_id, model, prompt_version, markdown, json.dumps(quotes)))
    conn.commit()


# --- runs: idea hashed, token-addressed, expiring ----------------------------

def create_run(conn: sqlite3.Connection, run_token: str, idea_hash: str,
               results: list[dict], retention_days: int = 30) -> str:
    expires = (_now() + timedelta(days=retention_days)).isoformat()
    conn.execute(
        "INSERT OR REPLACE INTO runs (run_token, idea_hash, created_at, expires_at, results_json) "
        "VALUES (?,?,?,?,?)",
        (run_token, idea_hash, _now().isoformat(), expires, json.dumps(results)))
    conn.commit()
    return run_token


def get_run(conn: sqlite3.Connection, run_token: str) -> dict | None:
    purge_expired_runs(conn)
    row = conn.execute(
        "SELECT run_token, idea_hash, created_at, expires_at, results_json FROM runs "
        "WHERE run_token=?", (run_token,)).fetchone()
    if not row:
        return None
    out = dict(row)
    out["results"] = json.loads(out.pop("results_json") or "[]")
    return out


def purge_expired_runs(conn: sqlite3.Connection) -> int:
    cur = conn.execute("DELETE FROM runs WHERE expires_at < ?", (_now().isoformat(),))
    conn.commit()
    return cur.rowcount
