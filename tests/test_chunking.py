"""Tests for sentence-aware chunking."""

import pytest

from ragkit.chunking import chunk_text, split_sentences


def test_split_sentences_basic():
    text = "First sentence. Second one! Third? Yes."
    assert len(split_sentences(text)) == 4


def test_split_sentences_keeps_abbreviations():
    text = "Dr. Smith went to Washington. Then he left."
    parts = split_sentences(text)
    assert parts[0] == "Dr. Smith went to Washington."


def test_split_empty():
    assert split_sentences("   ") == []


def test_chunk_text_single_chunk():
    chunks = chunk_text("Short text only.", max_chars=500)
    assert len(chunks) == 1
    assert chunks[0].source == "<memory>"


def test_chunk_text_respects_max_chars():
    sentences = " ".join(f"Sentence number {i} with some extra words to add length." for i in range(30))
    chunks = chunk_text(sentences, max_chars=200)
    assert len(chunks) > 1
    for chunk in chunks[:-1]:
        assert chunk.char_count <= 220  # soft limit


def test_chunk_overlap_carries_sentences():
    sentences = " ".join(f"Unique content {i} padding words here." for i in range(20))
    chunks = chunk_text(sentences, max_chars=150, overlap=1)
    assert len(chunks) > 1
    # with overlap, chunk N+1 should contain the last sentence of chunk N
    first_tail = chunks[0].text.split()[-1]
    assert first_tail in chunks[1].text


def test_invalid_args():
    with pytest.raises(ValueError):
        chunk_text("x", max_chars=0)
    with pytest.raises(ValueError):
        chunk_text("x", overlap=9)


def test_chunk_indices_sequential():
    chunks = chunk_text(" ".join(f"Line {i} of the document." for i in range(50)), max_chars=100)
    assert [c.index for c in chunks] == list(range(len(chunks)))