"""RAGKit: a tiny, dependency-free retrieval-augmented generation toolkit."""

__version__ = "0.1.0"

from .chunking import Chunk, chunk_text
from .embedding import TfidfEmbedder
from .index import Index, IndexStore
from .retriever import Retriever, RetrievedChunk

__all__ = [
    "Chunk",
    "chunk_text",
    "TfidfEmbedder",
    "Index",
    "IndexStore",
    "Retriever",
    "RetrievedChunk",
    "__version__",
]