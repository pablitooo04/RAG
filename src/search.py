import json
from pathlib import Path
from typing import Any

import bm25s  # type: ignore[import-untyped]
from pydantic import TypeAdapter

from .models import IndexedChunk, RetrievedSource


class Search:
    """Load a BM25 index and search over indexed repository chunks."""

    def __init__(self, index_dir: str = "data/processed"):
        """Initialize the search engine.

        Args:
            index_dir: Directory containing the saved BM25 index and chunks.
        """
        self.index_dir = Path(index_dir)
        self.retriever: bm25s.BM25 | None = None
        self.chunks: list[IndexedChunk] = []

    def load(self) -> None:
        """Load the persisted BM25 index and chunk metadata.

        Raises:
            FileNotFoundError: If the index or chunks file does not exist.
        """
        bm25_path = self.index_dir / "bm25_index"
        chunks_path = self.index_dir / "chunks" / "chunks.json"

        if not bm25_path.exists():
            raise FileNotFoundError(
                f"Index not found at {bm25_path}. ",
                "Run indexing first.")
        if not chunks_path.exists():
            raise FileNotFoundError(
                f"Chunks not found at {chunks_path}. ",
                "Run indexing first."
            )

        self.retriever = bm25s.BM25.load(str(bm25_path), load_corpus=False)
        with open(chunks_path, encoding="utf-8") as f:
            self.chunks = TypeAdapter(list[IndexedChunk]).validate_python(
                json.load(f)
            )

    def tokenize_query(self, query: str) -> Any:
        """Tokenize a search query the same way the
        corpus was tokenized.

        Args:
            query: The natural language query.

        Returns:
            Tokenized query, ready to be passed to search().
        """
        return bm25s.tokenize(query, stopwords="en")

    def search(self, query: str, k: int = 10) -> list[RetrievedSource]:
        """Search the indexed chunks for a query.

        Args:
            query: The natural language query.
            k: Number of top results to return.

        Returns:
            Retrieved source models with file path, character offsets,
            content and score.

        Raises:
            ValueError: If load() has not been called yet.
        """
        if self.retriever is None:
            raise ValueError("Index not loaded. Call load() first.")

        query_tokens = self.tokenize_query(query)
        k = min(k, len(self.chunks))
        indices, scores = self.retriever.retrieve(query_tokens, k=k)

        results: list[RetrievedSource] = []
        for idx, score in zip(indices[0], scores[0]):
            chunk = self.chunks[int(idx)]
            results.append(
                RetrievedSource(
                    file_path=chunk.file_path,
                    first_character_index=chunk.first_character_index,
                    last_character_index=chunk.last_character_index,
                    content=chunk.content,
                    score=float(score),
                )
            )

        return results
