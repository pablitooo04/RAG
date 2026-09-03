import fire
import json
from tqdm import tqdm

from .indexer import Indexer
from .generation import Generator
from .search import Search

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

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = "data/output/search_results",
    ) -> None:
        """Run search over every question in a dataset and save the results.

        Args:
            dataset_path: Path to the dataset JSON file (answered or unanswered).
            k: Number of top results to return per question.
            save_directory: Directory where results will be saved.
        """
        dataset_path = str(dataset_path)
        save_directory = str(save_directory)

        try:
            Path(save_directory).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            print(f"ERROR: Cannot create save_directory — {e}")
            return

        if not dataset_path.strip():
            print("ERROR: dataset_path cannot be empty")
            return

        if not Path(dataset_path).exists():
            print(f"ERROR: dataset_path '{dataset_path}' does not exist")
            return

        if not Path(dataset_path).is_file():
            print(f"ERROR: dataset_path '{dataset_path}' is not a file")
            return

        try:
            k = int(k)
        except (TypeError, ValueError):
            print("ERROR: k must be an integer")
            return

        if k <= 0:
            print("ERROR: k must be a positive integer")
            return

        try:
            with open(dataset_path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"ERROR: Failed to load dataset — {e}")
            return

        questions = data.get("rag_questions", [])
        if not questions:
            print("ERROR: No questions found in dataset")
            return

        searcher = Search()
        try:
            searcher.load()
        except FileNotFoundError as e:
            print(f"ERROR: {e}")
            return

        search_results = []
        for question in tqdm(questions, desc="Searching"):
            if "question" not in question or "question_id" not in question:
                print(f"WARNING: Skipping malformed question entry: {question}")
                continue
            try:
                retrieved = searcher.search(question["question"], k=k)
            except Exception as e:
                print(f"WARNING: Search failed for question {question.get('question_id', '?')} — {e}")
                continue

            search_results.append(
                {
                    "question_id": question["question_id"],
                    "question": question["question"],
                    "retrieved_sources": [
                        {
                            "file_path": r["file_path"],
                            "first_character_index": r["first_character_index"],
                            "last_character_index": r["last_character_index"],
                        }
                        for r in retrieved
                    ],
                }
            )

        output = {"search_results": search_results, "k": k}

        output_filename = Path(dataset_path).name
        output_path = Path(save_directory) / output_filename

        try:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(output, f, ensure_ascii=False, indent=2)
        except OSError as e:
            print(f"ERROR: Failed to save results — {e}")
            return

        print(f"Saved student_search_results to {output_path}")

    def answer(self, question: str, k: int = 10, max_new_tokens: int = 1000) -> None:
        """Answer a single question using retrieved context.

        Args:
            question: The user's question.
            k: Number of top results to retrieve as context.
            max_new_tokens: Maximum number of tokens to generate.
        """
        question = str(question)

        if not question.strip():
            print("ERROR: question cannot be empty.")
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

        try:
            results = searcher.search(question, k=k)
        except Exception as e:
            print(f"ERROR: Search failed — {e}")
            return

        if not results:
            print("No relevant context found for this question.")
            return

        try:
            generator = Generator()
        except Exception as e:
            print(f"ERROR: Failed to load model — {e}")
            return

        try:
            response = generator.answer(question, results, max_new_tokens=max_new_tokens)
        except Exception as e:
            print(f"ERROR: Generation failed — {e}")
            return

        print(response)


