"""Embedding backends.

RAGKit ships a pure-Python TF-IDF embedder so the whole toolkit runs with
zero dependencies. The :class:`Embedder` protocol makes it trivial to plug in
an API-based model later: anything with ``fit``/``encode`` works.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Protocol, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    """a about above after again against all am an and any are aren as at be
    because been before being below between both but by can cannot could
    didn wasn won would did do does doing down during each few for from
    further had hasn have having he her here hers herself him himself his
    how i if in into is it its itself just me more most my myself no nor not
    now of off on once only or other our ours ourselves out over own same
    she should so some such than that the their theirs them themselves then
    there these they this those through to too under until up very was
    weren what when where which while who whom why will with you your yours
    yourselves""".split()
)


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


class Embedder(Protocol):
    """Anything that can turn text into fixed-size vectors."""

    def fit(self, texts: Iterable[str]) -> "Embedder": ...

    def encode(self, texts: Sequence[str]) -> List[List[float]]: ...


class TfidfEmbedder:
    """Deterministic TF-IDF vectors with sublinear scaling and L2 norm.

    Vocabulary is built during :meth:`fit`; unknown words at encode time are
    ignored. Vectors are sparse-dense hybrids: plain lists of floats sized by
    the vocabulary, which is fine for corpora up to a few tens of thousands of
    chunks.
    """

    def __init__(self) -> None:
        self.vocabulary: Dict[str, int] = {}
        self.idf: List[float] = []
        self._fitted = False

    @property
    def fitted(self) -> bool:
        return self._fitted

    @property
    def dim(self) -> int:
        return len(self.vocabulary)

    def fit(self, texts: Iterable[str]) -> "TfidfEmbedder":
        doc_count = 0
        df: Counter = Counter()
        for text in texts:
            tokens = set(tokenize(text))
            if not tokens:
                continue
            doc_count += 1
            df.update(tokens)

        self.vocabulary = {term: idx for idx, (term, _) in enumerate(sorted(df.items()))}
        self.idf = [
            math.log((1 + doc_count) / (1 + df[term])) + 1.0
            for term in self.vocabulary
        ]
        self._fitted = True
        return self

    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        if not self._fitted:
            raise RuntimeError("embedder is not fitted; call fit() first")
        out: List[List[float]] = []
        for text in texts:
            vector = [0.0] * self.dim
            counts = Counter(tokenize(text))
            if counts:
                total = len(list(counts.elements()))
                for term, count in counts.items():
                    idx = self.vocabulary.get(term)
                    if idx is not None:
                        vector[idx] = (1 + math.log(count)) * self.idf[idx]
                norm = math.sqrt(sum(v * v for v in vector))
                if norm > 0:
                    vector = [v / norm for v in vector]
            out.append(vector)
        return out


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError("dimension mismatch")
    dot = sum(x * y for x, y in zip(a, b))
    return dot  # inputs are expected to be L2-normalized