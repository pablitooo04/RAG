import json
from pathlib import Path

import bm25s

from chunker import get_all_chunks


class Indexer:
    """Build and persist a BM25 index over a repository's chunks."""

    def __init__(self, repository_path: str, index_dir: str = "data/processed"):
        """Initialize the indexer.

        Args:
            repository_path: Path to the repository to index.
            index_dir: Directory where the index and chunks will be saved.
        """
        self.repository_path = repository_path
        self.index_dir = Path(index_dir)
        self.chunks: list[dict[str, object]] = []
        self.retriever: bm25s.BM25 | None = None

    def build(self) -> None:
        """Chunk the repository and build the BM25 index in memory."""
        self.chunks = get_all_chunks(self.repository_path)

        corpus = [str(chunk["content"]) for chunk in self.chunks]
        corpus_tokens = bm25s.tokenize(corpus, stopwords="en")

        self.retriever = bm25s.BM25()
        self.retriever.index(corpus_tokens)

    def save(self) -> None:
        """Persist the BM25 index and chunk metadata to disk."""

        self.index_dir.mkdir(parents=True, exist_ok=True)

        # Sauvegarde l'index BM25 lui-même
        self.retriever.save(str(self.index_dir / "bm25_index"))

        # Sauvegarde les métadonnées des chunks (pour retrouver file_path, etc.)
        chunks_path = self.index_dir / "chunks" / "chunks.json"
        chunks_path.parent.mkdir(parents=True, exist_ok=True)
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False)


if __name__ == "__main__":
    indexer = Indexer("data/raw/vllm-0.10.1/")
    indexer.build()
    indexer.save()
    print(f"Indexed {len(indexer.chunks)} chunks")