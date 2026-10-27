"""Persistent chunk index.

The index stores chunks together with their TF-IDF vectors and persists to a
single JSON file. It is intentionally simple: good enough for personal
notebooks, wikis and docs up to tens of thousands of chunks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from .chunking import Chunk


class Index:
    """In-memory store of chunks and their vectors."""

    def __init__(self) -> None:
        self.chunks: List[Chunk] = []
        self.vectors: List[List[float]] = []
        self._by_id: Dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunk: Chunk, vector: List[float]) -> str:
        chunk_id = f"{chunk.source}#{chunk.index}"
        if chunk_id in self._by_id:
            self._by_id.pop(chunk_id)
            self.chunks.pop(self._by_id.get("_last", -1))  # no-op fallback
        self._by_id[chunk_id] = len(self.chunks)
        self.chunks.append(chunk)
        self.vectors.append(vector)
        return chunk_id

    def get(self, chunk_id: str) -> Optional[Chunk]:
        idx = self._by_id.get(chunk_id)
        return self.chunks[idx] if idx is not None else None


class IndexStore:
    """JSON persistence for :class:`Index` plus vocabulary metadata."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def save(self, index: Index, vocabulary: Dict[str, int], idf: List[float]) -> None:
        payload = {
            "version": 1,
            "vocabulary": vocabulary,
            "idf": idf,
            "chunks": [
                {
                    "text": c.text,
                    "source": c.source,
                    "index": c.index,
                    "metadata": c.metadata,
                    "vector": v,
                }
                for c, v in zip(index.chunks, index.vectors)
            ],
        }
        self.path.write_text(json.dumps(payload), encoding="utf-8")

    def load(self) -> Index:
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        index = Index()
        for entry in payload["chunks"]:
            chunk = Chunk(
                text=entry["text"],
                source=entry["source"],
                index=entry["index"],
                metadata=entry.get("metadata", {}),
            )
            index.add(chunk, entry["vector"])
        return index

    def load_vocabulary(self) -> Dict[str, int]:
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        return payload["vocabulary"]

    def load_idf(self) -> List[float]:
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        return payload.get("idf", [0.0] * len(payload["vocabulary"]))