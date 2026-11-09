"""Command line interface for RAGKit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .retriever import DEFAULT_INDEX_PATH, Retriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragkit",
        description="A tiny, dependency-free retrieval toolkit for RAG.",
        epilog=(
            "examples:\n"
            "  ragkit add docs/ notes/*.md\n"
            "  ragkit build\n"
            "  ragkit query \"how does retry work?\" --top 3\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="ingest files or directories")
    add.add_argument("paths", nargs="+", help="files or directories (.txt/.md/.rst)")
    add.add_argument("--index", default=DEFAULT_INDEX_PATH)

    build = sub.add_parser("build", help="(re)build the retrieval index")
    build.add_argument("--index", default=DEFAULT_INDEX_PATH)

    query = sub.add_parser("query", help="retrieve the most relevant chunks")
    query.add_argument("text", help="question or query text")
    query.add_argument("--index", default=DEFAULT_INDEX_PATH)
    query.add_argument("--top", type=int, default=3)
    query.add_argument("--min-score", type=float, default=0.0)
    query.add_argument("--json", action="store_true", help="machine-readable output")

    parser.add_argument("--version", action="version", version=f"ragkit {__version__}")
    return parser


def cmd_add(args) -> int:
    # ingest then immediately build so 'add' is one-step
    retriever = Retriever(args.index)
    try:
        retriever.load()
    except (FileNotFoundError, ValueError):
        pass
    n = retriever.ingest_paths(args.paths)
    retriever.build()
    print(f"ingested {n} chunk(s); index rebuilt at {args.index}")
    return 0


def cmd_build(args) -> int:
    retriever = Retriever(args.index)
    try:
        retriever.load()
        retriever.build()
    except (FileNotFoundError, ValueError) as exc:
        print(f"ragkit: {exc}", file=sys.stderr)
        return 2
    print(f"index rebuilt: {len(retriever.index)} chunk(s) at {args.index}")
    return 0


def cmd_query(args) -> int:
    retriever = Retriever(args.index)
    try:
        retriever.load()
    except FileNotFoundError:
        print(f"ragkit: no index at {args.index}; run 'ragkit add' first", file=sys.stderr)
        return 2
    results = retriever.query(args.text, top_k=args.top, min_score=args.min_score)
    if not results:
        if not args.json:
            print("no relevant chunks found")
        return 1
    if args.json:
        import json

        print(
            json.dumps(
                [
                    {
                        "source": r.chunk.source,
                        "index": r.chunk.index,
                        "score": round(r.score, 4),
                        "text": r.chunk.text,
                    }
                    for r in results
                ],
                indent=2,
            )
        )
    else:
        for r in results:
            preview = r.chunk.text[:200].replace("\n", " ")
            print(f"[{r.score:.3f}] {r.chunk.source}#{r.chunk.index}: {preview}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return {"add": cmd_add, "build": cmd_build, "query": cmd_query}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())