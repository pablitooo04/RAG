import json
from pathlib import Path

import bm25s  # type: ignore[import-untyped]

from .chunker import get_all_chunks
from .models import IndexedChunk


class Indexer:
    """Build and persist a BM25 index over a repository's chunks."""

    def __init__(
        self, repository_path: str,
        index_dir: str = "data/processed",
        max_chunk_size: int = 2000,
    ):
        """Initialize the indexer.

        Args:
            repository_path: Path to the repository to index.
            index_dir: Directory where the index and chunks will be saved.
            max_chunk_size: Maximum chunk size in characters.
        """
        self.repository_path = repository_path
        self.index_dir = Path(index_dir)
        self.max_chunk_size = max_chunk_size
        self.chunks: list[IndexedChunk] = []
        self.retriever: bm25s.BM25 | None = None

    def build(self) -> None:
        """Chunk the repository and build the BM25 index in memory."""
        self.chunks = get_all_chunks(
            self.repository_path,
            max_chunk_size=self.max_chunk_size,
        )

        corpus = [chunk.content for chunk in self.chunks]
        corpus_tokens = bm25s.tokenize(corpus, stopwords="en")

        self.retriever = bm25s.BM25()
        self.retriever.index(corpus_tokens)

    def save(self) -> None:
        """Persist the BM25 index and chunk metadata to disk."""

        self.index_dir.mkdir(parents=True, exist_ok=True)

        if self.retriever is None:
            raise ValueError("Index not built. Call build() first.")
        self.retriever.save(str(self.index_dir / "bm25_index"))

        chunks_path = self.index_dir / "chunks" / "chunks.json"
        chunks_path.parent.mkdir(parents=True, exist_ok=True)
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(
                [chunk.model_dump() for chunk in self.chunks],
                f,
                ensure_ascii=False,
            )
