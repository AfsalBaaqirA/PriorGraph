"""Hosted Postgres backend (only runs when TEST_DATABASE_URL is set)."""
import os
import uuid

import pytest

from src.db import (connect_db, create_run, get_llm_cache, get_relevance, get_run,
                    get_summary, log_llm_call, set_llm_cache, set_relevance, set_summary)

DSN = os.environ.get("TEST_DATABASE_URL", "")


@pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL not set")
def test_postgres_caches_and_runs(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DSN)
    conn = connect_db()
    tag = uuid.uuid4().hex[:8]
    try:
        doc_id, idea_hash, token = f"arxiv:{tag}", f"idea-{tag}", f"tok-{tag}"

        assert get_llm_cache(conn, f"llm-{tag}") is None
        set_llm_cache(conn, f"llm-{tag}", "model-a", "openrouter", "cached response")
        set_llm_cache(conn, f"llm-{tag}", "model-a", "openrouter", "updated response")
        assert get_llm_cache(conn, f"llm-{tag}") == "updated response"
        log_llm_call(conn, f"llm-{tag}", "openrouter", "model-a", "fast", "ok")

        set_summary(conn, doc_id, "model-a", "v1", "Summary text")
        set_summary(conn, doc_id, "model-a", "v1", "Summary v2")
        got = get_summary(conn, doc_id, "v1")
        assert got["summary"] == "Summary v2" and got["model"] == "model-a"

        set_relevance(conn, idea_hash, doc_id, "model-a", "v1",
                      "Aligns because X.", ["verified quote one"])
        rel = get_relevance(conn, idea_hash, doc_id, "v1")
        assert rel["markdown"] == "Aligns because X." and rel["quotes"] == ["verified quote one"]
        assert get_relevance(conn, "other-idea", doc_id, "v1") is None

        create_run(conn, token, idea_hash, [{"doc_id": doc_id}], retention_days=30)
        run = get_run(conn, token)
        assert run["idea_hash"] == idea_hash and run["results"][0]["doc_id"] == doc_id

        create_run(conn, f"{token}-old", idea_hash, [], retention_days=-1)
        assert get_run(conn, f"{token}-old") is None
    finally:
        conn.close()
