"""SQLite WAL + global/personal caches, and verbatim quote verification."""
import pytest

from src.agents.critic import quote_found, verified_quotes
from src.data.arxiv import parse_arxiv_atom
from src.db import (connect_db, create_run, get_relevance, get_run, get_summary,
                    set_relevance, set_summary)


def test_wal_and_caches(tmp_path):
    conn = connect_db(tmp_path / "test.db")
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"

    assert get_summary(conn, "arxiv:1", "v1") is None
    set_summary(conn, "arxiv:1", "model-a", "v1", "Summary text")
    got = get_summary(conn, "arxiv:1", "v1")
    assert got["summary"] == "Summary text" and got["model"] == "model-a"

    set_relevance(conn, "idea-hash-1", "arxiv:1", "model-a", "v1",
                  "Aligns because X.", ["verified quote one"])
    rel = get_relevance(conn, "idea-hash-1", "arxiv:1", "v1")
    assert rel["markdown"] == "Aligns because X." and rel["quotes"] == ["verified quote one"]
    assert get_relevance(conn, "other-idea", "arxiv:1", "v1") is None

    create_run(conn, "tok123", "idea-hash-1", [{"doc_id": "arxiv:1"}], retention_days=30)
    run = get_run(conn, "tok123")
    assert run["idea_hash"] == "idea-hash-1" and run["results"][0]["doc_id"] == "arxiv:1"

    create_run(conn, "oldtok", "idea-hash-1", [], retention_days=-1)
    assert get_run(conn, "oldtok") is None  # expired runs purged
    conn.close()


def test_quote_verification():
    texts = ["A system for MRI tumor segmentation using convolutional networks."]
    assert quote_found("MRI tumor segmentation using convolutional networks", texts)
    assert quote_found("system for MRI tumor ... using convolutional", texts) is False
    assert not quote_found("completely invented wording here ok", texts)
    assert verified_quotes(
        ["MRI tumor segmentation using convolutional networks", "invented phrase here now"],
        texts) == ["MRI tumor segmentation using convolutional networks"]


def test_parse_arxiv_atom():
    xml = """<feed xmlns="http://www.w3.org/2005/Atom">
      <entry><id>http://arxiv.org/abs/1701.00001v3</id>
      <title>Deep MRI Segmentation</title><summary>We segment tumors.</summary>
      <published>2017-01-03T00:00:00Z</published>
      <category term="cs.CV"/><category term="eess.IV"/></entry></feed>"""
    papers = parse_arxiv_atom(xml)
    assert len(papers) == 1
    p = papers[0]
    assert p["doc_id"] == "arxiv:1701.00001"
    assert p["url"] == "https://arxiv.org/abs/1701.00001"
    assert p["date"] == "2017-01-03" and p["source_type"] == "paper"
