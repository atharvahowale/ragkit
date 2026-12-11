# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-11-09

First usable release.

### Added

- Sentence-based chunker with configurable size and overlap
- Pluggable embedding backends: deterministic hash embedder (no API key
  required) and an HTTP backend for hosted models
- Vector index with cosine similarity and persisted IDF weights
- Hybrid retriever combining dense similarity with lexical scoring
- Command line interface: `index`, `ask` and `eval` subcommands