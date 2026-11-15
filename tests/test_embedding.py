"""Tests for the TF-IDF embedder."""

import math

import pytest

from ragkit.embedding import TfidfEmbedder, cosine, tokenize


def test_tokenize_removes_stopwords():
    tokens = tokenize("the quick brown fox is available")
    assert "the" not in tokens
    assert "is" not in tokens
    assert "fox" in tokens


def test_embedder_requires_fit():
    with pytest.raises(RuntimeError):
        TfidfEmbedder().encode(["hello"])


def test_encode_vectors_are_normalized():
    embedder = TfidfEmbedder().fit(["alpha beta gamma", "delta epsilon zeta"])
    vecs = embedder.encode(["alpha beta", "delta"])
    for v in vecs:
        assert abs(math.sqrt(sum(x * x for x in v)) - 1.0) < 1e-9


def test_similar_texts_score_higher():
    corpus = [
        "the retry policy uses exponential backoff",
        "connection pooling reduces latency",
        "authentication happens via api key",
    ]
    embedder = TfidfEmbedder().fit(corpus)
    q = embedder.encode(["exponential backoff in retries"])[0]
    scores = [cosine(q, v) for v in embedder.encode(corpus)]
    assert scores[0] == max(scores)


def test_unknown_words_ignored():
    embedder = TfidfEmbedder().fit(["known words here"])
    vec = embedder.encode(["totally unknown zzxq qqqq"])[0]
    assert sum(1 for x in vec if x != 0.0) == 0


def test_idf_prefers_rare_terms():
    corpus = ["common common rare", "common common other", "common common stuff"]
    embedder = TfidfEmbedder().fit(corpus)
    rare_idx = embedder.vocabulary["rare"]
    common_idx = embedder.vocabulary["common"]
    assert embedder.idf[rare_idx] > embedder.idf[common_idx]