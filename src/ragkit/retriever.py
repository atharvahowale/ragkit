"""Retrieval: build an index from documents and query it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from .chunking import Chunk, chunk_text
from .embedding import TfidfEmbedder, cosine
from .index import Index, IndexStore

DEFAULT_INDEX_PATH = "ragkit_index.json"


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


class Retriever:
    """High-level facade: ingest documents, build the index, answer queries."""

    def __init__(self, index_path: Path | str = DEFAULT_INDEX_PATH) -> None:
        self.store = IndexStore(index_path)
        self.index = Index()
        self.embedder = TfidfEmbedder()
        self._built = False

    def ingest_text(self, text: str, source: str = "<memory>", **chunk_kwargs) -> int:
        """Chunk raw text and add it to the in-memory index (needs a rebuild)."""
        chunks = chunk_text(text, source=source, **chunk_kwargs)
        self._pending = getattr(self, "_pending", []) + chunks
        return len(chunks)

    def ingest_file(self, path: Path | str, **chunk_kwargs) -> int:
        p = Path(path)
        return self.ingest_text(p.read_text(encoding="utf-8"), source=p.name, **chunk_kwargs)

    def ingest_paths(self, paths, **chunk_kwargs) -> int:
        if isinstance(paths, (str, Path)):
            paths = [paths]
        total = 0
        for path in paths:
            p = Path(path)
            if p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_file() and child.suffix in (".txt", ".md", ".rst"):
                        total += self.ingest_file(child, **chunk_kwargs)
            elif p.is_file():
                total += self.ingest_file(p, **chunk_kwargs)
        return total

    def build(self) -> "Retriever":
        """(Re)fit the embedder and vectors over everything ingested."""
        pending = getattr(self, "_pending", [])
        if not pending and len(self.index) == 0:
            raise ValueError("nothing ingested yet; call ingest_* first")

        if pending:
            all_chunks = pending + self.index.chunks
        else:
            all_chunks = self.index.chunks

        self.embedder.fit([c.text for c in all_chunks])
        vectors = self.embedder.encode([c.text for c in all_chunks])

        index = Index()
        for chunk, vector in zip(all_chunks, vectors):
            index.add(chunk, vector)
        self.index = index
        self.store.save(index, self.embedder.vocabulary, self.embedder.idf)
        self._pending = []
        self._built = True
        return self

    def load(self) -> "Retriever":
        """Load a previously built index from disk."""
        self.index = self.store.load()
        vocabulary = self.store.load_vocabulary()
        self.embedder.vocabulary = vocabulary
        self.embedder.idf = self.store.load_idf()
        self.embedder._fitted = True
        self._built = True
        return self

    def query(self, text: str, top_k: int = 3, min_score: float = 0.0) -> List[RetrievedChunk]:
        if not self._built and len(self.index) > 0:
            self.load()
        if len(self.index) == 0:
            raise RuntimeError("index is empty; build() or load() first")

        q_vec = self.embedder.encode([text])[0]
        scored = [
            RetrievedChunk(chunk=chunk, score=cosine(q_vec, vector))
            for chunk, vector in zip(self.index.chunks, self.index.vectors)
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return [r for r in scored[:top_k] if r.score > min_score]