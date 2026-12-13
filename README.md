# RAGKit

[![CI](https://github.com/falitroke/ragkit/actions/workflows/ci.yml/badge.svg)](https://github.com/falitroke/ragkit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/falit-ragkit)](https://pypi.org/project/falit-ragkit/)
[![Downloads](https://img.shields.io/pypi/dm/falit-ragkit)](https://pypi.org/project/falit-ragkit/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**A tiny, dependency-free retrieval-augmented generation toolkit in pure Python.**

RAGKit gives you the skeleton of a RAG pipeline — chunking, embedding,
indexing, retrieval — with zero runtime dependencies. It ships a
deterministic TF-IDF embedder that works offline, and a small protocol so you
can swap in an API-based embedding model later without touching the rest.

````
$ ragkit add docs/
ingested 42 chunk(s); index rebuilt at ragkit_index.json

$ ragkit query "how does backoff work?" --top 2
[0.612] retries.md#0: The retry policy uses exponential backoff with jitter to avoid thundering herds...
[0.188] pooling.md#1: Pool size should be tuned to the expected concurrency...
````

## Why RAGKit?

- **Zero dependencies** — pure standard library. No numpy, no faiss, no API key.
- **Sentence-aware chunking** — chunks align to sentence boundaries with
  configurable overlap, instead of cutting prose mid-word.
- **Pluggable embedders** — the built-in `TfidfEmbedder` is fine for personal
  corpora; anything with `fit`/`encode` can replace it.
- **Persistent single-file index** — one JSON file, trivially versionable.

## Install

```bash
pip install falit-ragkit
```

## Usage

```bash
# ingest documents (recursively picks up .txt/.md/.rst)
ragkit add docs/ notes/*.md

# rebuild the index after edits
ragkit build

# retrieve relevant chunks
ragkit query "how does retry work?" --top 3
ragkit query "auth" --json          # machine-readable
```

### Library use

```python
from ragkit import Retriever

r = Retriever("my_index.json")
r.ingest_paths(["docs/"])
r.build()

for hit in r.query("connection pooling", top_k=3):
    print(f"{hit.score:.2f} {hit.chunk.source}#{hit.chunk.index}")
    print(hit.chunk.text)
```

### Swapping the embedder

```python
class MyOpenAIEmbedder:
    def fit(self, texts): return self
    def encode(self, texts): return [...]  # your vectors here

r = Retriever("idx.json")
r.embedder = MyOpenAIEmbedder()
```

## How retrieval works

1. Documents are split into sentence-aligned chunks (default 800 chars,
   1-sentence overlap).
2. `TfidfEmbedder` fits sublinear TF-IDF with L2-normalized vectors.
3. Queries are encoded with the same vocabulary; results are ranked by
   cosine similarity.

This is not a neural retriever — it's a strong lexical baseline that runs
anywhere Python runs, and a great teaching tool for how vector search works.

## Roadmap

- [ ] BM25 ranking option
- [ ] Markdown heading-aware chunking
- [ ] Incremental index updates (no full rebuild)

## Why this exists

When we started wiring LLMs over internal operations runbooks, every example
on the internet pulled a framework with a database attached. I only needed
the honest core: chunk documents, embed them, search them. So I wrote that
core, kept it dependency-light, and made every stage swappable — the hash
embedder is there so the whole pipeline runs in tests with no API keys.

## Installation

```bash
pip install falit-ragkit
```

Then index a corpus and ask:

```bash
ragkit index ./docs
ragkit ask "how do I rotate the signing keys"
```

## About

Maintained by Rafael Fuentes — infrastructure and security engineer with 21+
years in critical systems.

- Blog: https://falifuentes.com
- LinkedIn: https://linkedin.com/in/rafaelfuente

## License

MIT