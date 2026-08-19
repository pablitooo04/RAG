import fire

from indexer import Indexer
from search import Search

from pathlib import Path


class Cli:
    """Command-line interface for the RAG system."""

    def index(
        self, repository_path: str = "data/raw/vllm-0.10.1/",
        max_chunk_size: int = 2000
    ) -> None:
        """Index a repository and save the searchable knowledge base.

        Args:
            repository_path: Path to the repository to index.
            max_chunk_size: Maximum size of each chunk, in characters.
        """
        repository_path = str(repository_path)

        if not repository_path.strip():
            print("ERROR: repository_path cannot be empty")
            return

        if not Path(repository_path).exists():
            print(f"ERROR: repository_path '{repository_path}' does not exist")
            return

        if not Path(repository_path).is_dir():
            print(
                f"ERROR: repository_path '{repository_path}' ",
                "is not a directory")
            return

        try:
            max_chunk_size = int(max_chunk_size)
        except (TypeError, ValueError):
            print("ERROR: max_chunk_size must be an integer")
            return

        if max_chunk_size <= 0:
            print("ERROR: max_chunk_size must be a positive integer")
            return

        print(
            f"Indexing {repository_path}",
            "(max_chunk_size={max_chunk_size})..."
        )

        try:
            indexer = Indexer(repository_path)
            indexer.build()
            indexer.save()
        except ValueError as e:
            print(f"ERROR: Failed to build index — {e}")
            return
        except OSError as e:
            print(f"ERROR: Failed to save index — {e}")
            return

        print(f"SUCCESS: Indices saved under {indexer.index_dir}/")

    def search(self, query: str, k: int = 10) -> None:
        """Search the indexed knowledge base for a single query.

        Args:
            query: The natural language query.
            k: Number of top results to return.
        """
        query = str(query)

        if not isinstance(query, str) or not query.strip():
            print("ERROR: query must be a non-empty string.")
            return

        try:
            k = int(k)
        except (TypeError, ValueError):
            print("ERROR: k must be an integer")
            return

        if k <= 0:
            print("ERROR: k must be a positive integer")
            return

        searcher = Search()
        try:
            searcher.load()
        except FileNotFoundError as e:
            print(f"ERROR: {e}")
            return

        results = searcher.search(query, k=k)

        if not results:
            print("No results found.")
            return

        for i, r in enumerate(results, start=1):
            print(
                f"#{i}: {r['file_path']} ",
                f"[{r['first_character_index']}:",
                f"{r['last_character_index']}] ",
                f"(score={r['score']:.3f})"
            )


if __name__ == "__main__":
    fire.Fire(Cli)
