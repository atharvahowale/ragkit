"""Sentence-aware text chunking.

Naive fixed-size chunking cuts sentences in half and destroys meaning.
RAGKit chunks on sentence boundaries with a soft target size and optional
overlap, which measurably improves retrieval quality on prose.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_WHITESPACE = re.compile(r"[ \t]+")


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of text."""

    text: str
    source: str
    index: int
    metadata: dict = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        return len(self.text)


def split_sentences(text: str) -> List[str]:
    """Split text into sentences, keeping abbreviations roughly intact."""
    text = _WHITESPACE.sub(" ", text).strip()
    if not text:
        return []
    # protect common abbreviations from splitting
    protected = re.sub(r"\b(Mr|Mrs|Ms|Dr|Prof|vs|etc|e\.g|i\.e)\.", r"\1<DOT>", text)
    parts = _SENTENCE_END.split(protected)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def chunk_text(
    text: str,
    source: str = "<memory>",
    max_chars: int = 800,
    min_chars: int = 80,
    overlap: int = 1,
) -> List[Chunk]:
    """Chunk text into sentence-aligned pieces.

    Chunks grow until ``max_chars`` is reached, then a new chunk starts.
    ``overlap`` sentences are carried over to keep context across boundaries.
    Short trailing fragments are merged into the previous chunk when possible.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap > 5:
        raise ValueError("overlap must be in [0, 5]")

    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: List[Chunk] = []
    current: List[str] = []
    current_len = 0
    index = 0

    def flush() -> None:
        nonlocal index, current, current_len
        if not current:
            return
        body = " ".join(current)
        chunks.append(
            Chunk(text=body, source=source, index=index)
        )
        index += 1
        carry = current[-overlap:] if overlap else []
        current = list(carry)
        current_len = sum(len(s) + 1 for s in current)

    for sentence in sentences:
        if current and current_len + len(sentence) + 1 > max_chars:
            flush()
        current.append(sentence)
        current_len += len(sentence) + 1

    # merge a tiny trailing fragment into the previous chunk
    if chunks and current and current_len < min_chars and len(current) <= overlap + 1:
        chunks[-1] = Chunk(
            text=chunks[-1].text + " " + " ".join(current),
            source=source,
            index=chunks[-1].index,
        )
    elif current:
        chunks.append(Chunk(text=" ".join(current), source=source, index=index))

    return chunks