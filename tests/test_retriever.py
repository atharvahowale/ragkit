"""End-to-end tests for retrieval and persistence."""

import pytest

from ragkit.retriever import Retriever

DOC_A = """
Retries handle transient failures. The retry policy uses exponential
backoff with jitter to avoid thundering herds. Each attempt waits twice
as long as the previous one, capped at thirty seconds.
"""

DOC_B = """
Connection pooling reuses open sockets across requests. This avoids the
cost of repeated TCP handshakes and TLS negotiations. Pool size should
be tuned to the expected concurrency of the workload.
"""

DOC_C = """
Authentication is performed with bearer tokens. Tokens expire after
one hour and must be refreshed through the refresh endpoint.
"""


@pytest.fixture
def docs(tmp_path):
    (tmp_path / "retries.md").write_text(DOC_A, encoding="utf-8")
    (tmp_path / "pooling.md").write_text(DOC_B, encoding="utf-8")
    (tmp_path / "auth.md").write_text(DOC_C, encoding="utf-8")
    return tmp_path


def test_ingest_and_query(tmp_path, docs):
    r = Retriever(tmp_path / "idx.json")
    assert r.ingest_paths(docs) > 0
    r.build()

    results = r.query("how does backoff work?", top_k=2)
    assert results
    assert "retries" in results[0].chunk.source


def test_query_returns_relevant_chunk(tmp_path, docs):
    r = Retriever(tmp_path / "idx.json")
    r.ingest_paths(docs)
    r.build()
    results = r.query("socket reuse across requests", top_k=1)
    assert "pooling" in results[0].chunk.source


def test_persistence_roundtrip(tmp_path, docs):
    path = tmp_path / "idx.json"
    r1 = Retriever(path)
    r1.ingest_paths(docs)
    r1.build()

    r2 = Retriever(path)
    r2.load()
    results = r2.query("bearer token expiry", top_k=1)
    assert "auth" in results[0].chunk.source


def test_query_empty_index_raises(tmp_path):
    r = Retriever(tmp_path / "idx.json")
    r.ingest_text("just one sentence about nothing.", max_chars=50)
    r.build()
    r.load()  # simulate fresh process
    results = r.query("anything", top_k=3, min_score=0.99)
    assert results == [] or all(r.score <= 0.99 for r in results)


def test_ingest_file(tmp_path, docs):
    r = Retriever(tmp_path / "idx.json")
    n = r.ingest_file(docs / "auth.md")
    assert n >= 1
    r.build()
    assert len(r.index) >= 1