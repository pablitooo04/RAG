import json
from tqdm import tqdm  # type: ignore[import-untyped]
from pydantic import ValidationError

from .indexer import Indexer
from .generation import Generator
from .search import Search
from .evaluate import compute_recall
from .models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    RetrievedSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)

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

        if max_chunk_size <= 0 or max_chunk_size > 2000:
            print("ERROR: max_chunk_size must be between 1 and 2000")
            return

        print(
            f"Indexing {repository_path}",
            f"(max_chunk_size={max_chunk_size})..."
        )

        try:
            indexer = Indexer(
                repository_path,
                max_chunk_size=max_chunk_size,
            )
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
        query = UnansweredQuestion(question=str(query)).question

        if not query.strip():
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

        print(f"Searching for documentation for \"{query}\"")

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
                f"#{i}: {r.file_path} ",
                f"[{r.first_character_index}:",
                f"{r.last_character_index}] ",
                f"(score={r.score:.3f})"
            )

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = "data/output/search_results",
    ) -> None:
        """Run search over every question in a dataset and save the results.

        Args:
            dataset_path: Path to the dataset JSON file.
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
                dataset = RagDataset.model_validate(json.load(f))
        except (OSError, json.JSONDecodeError, ValidationError) as e:
            print(f"ERROR: Failed to load dataset — {e}")
            return

        questions = dataset.rag_questions
        if not questions:
            print("ERROR: No questions found in dataset")
            return

        searcher = Search()
        try:
            searcher.load()
        except FileNotFoundError as e:
            print(f"ERROR: {e}")
            return

        search_results: list[MinimalSearchResults] = []
        for question in tqdm(questions, desc="Searching"):
            try:
                retrieved = searcher.search(question.question, k=k)
            except Exception as e:
                print(
                    "WARNING: Search failed for question ",
                    f"{question.question_id} — {e}"
                )
                continue

            search_results.append(
                MinimalSearchResults(
                    question_id=question.question_id,
                    question=question.question,
                    retrieved_sources=[
                        MinimalSource(
                            file_path=r.file_path,
                            first_character_index=r.first_character_index,
                            last_character_index=r.last_character_index,
                        ) for r in retrieved
                    ],
                )
            )

        output = StudentSearchResults(search_results=search_results, k=k)

        output_filename = Path(dataset_path).name
        output_path = Path(save_directory) / output_filename

        try:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(output.model_dump_json(indent=2))
        except OSError as e:
            print(f"ERROR: Failed to save results — {e}")
            return

        print(f"Saved student_search_results to {output_path}")

    def answer(self, question: str,
               k: int = 10, max_new_tokens: int = 1000) -> None:
        """Answer a single question using retrieved context.

        Args:
            question: The user's question.
            k: Number of top results to retrieve as context.
            max_new_tokens: Maximum number of tokens to generate.
        """
        question = UnansweredQuestion(question=str(question)).question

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
            response = generator.answer(
                question, results, max_new_tokens=max_new_tokens
            )
        except Exception as e:
            print(f"ERROR: Generation failed — {e}")
            return

        print(response)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
        max_new_tokens: int = 1000,
    ) -> None:
        """Generate answers for a saved set of search results."""
        if max_new_tokens <= 0:
            print("ERROR: max_new_tokens must be a positive integer")
            return

        try:
            with open(student_search_results_path, encoding="utf-8") as f:
                search_results = StudentSearchResults.model_validate(
                    json.load(f)
                )
        except (OSError, json.JSONDecodeError, ValidationError) as e:
            print(f"ERROR: Failed to load search results — {e}")
            return

        generator: Generator | None = None
        answered_questions: list[MinimalAnswer] = []

        for item in tqdm(search_results.search_results, desc="Answering"):
            context_sources: list[RetrievedSource] = []
            for source in item.retrieved_sources:
                try:
                    source_text = Path(source.file_path).read_text(
                        encoding="utf-8",
                        errors="ignore",
                    )
                except OSError as e:
                    print(f"WARNING: Could not read {source.file_path} — {e}")
                    continue

                start = source.first_character_index
                end = source.last_character_index
                if start < 0 or end < start or end > len(source_text):
                    print(
                        "WARNING: Invalid source range for "
                        f"{source.file_path} [{start}:{end}]"
                    )
                    continue

                context_sources.append(RetrievedSource(
                    **source.model_dump(),
                    content=source_text[start:end],
                    score=0.0,
                ))

            if context_sources:
                try:
                    if generator is None:
                        generator = Generator()
                    answer_text = generator.answer(
                        item.question,
                        context_sources,
                        max_new_tokens=max_new_tokens,
                    )
                except Exception as e:
                    print(
                        f"ERROR: Failed to generate answer for "
                        f"{item.question_id} — {e}"
                    )
                    return
            else:
                answer_text = "No readable source context was found."

            answered_questions.append(MinimalAnswer(
                question_id=item.question_id,
                question=item.question,
                retrieved_sources=item.retrieved_sources,
                answer=answer_text,
            ))

        output = StudentSearchResultsAndAnswer(
            search_results=answered_questions,
            k=search_results.k,
        )
        output_path = Path(save_directory)
        try:
            output_path.mkdir(parents=True, exist_ok=True)
            result_path = output_path / Path(student_search_results_path).name
            result_path.write_text(
                output.model_dump_json(indent=2),
                encoding="utf-8",
            )
        except OSError as e:
            print(f"ERROR: Failed to save answers — {e}")
            return

        print(f"Saved student_search_results_and_answer to {result_path}")

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Report recall@k against an answered-question dataset."""
        try:
            with open(student_search_results_path, encoding="utf-8") as f:
                student_results = StudentSearchResults.model_validate(
                    json.load(f)
                )
            with open(dataset_path, encoding="utf-8") as f:
                dataset = RagDataset.model_validate(json.load(f))
        except (OSError, json.JSONDecodeError, ValidationError) as e:
            print(f"ERROR: Failed to load evaluation data — {e}")
            return

        if not dataset.rag_questions:
            print("ERROR: Ground-truth dataset contains no questions")
            return

        if any(
            not isinstance(question, AnsweredQuestion)
            for question in dataset.rag_questions
        ):
            print(
                "ERROR: Ground-truth dataset",
                "must contain answered questions"
            )
            return

        student_by_id = {
            result.question_id: result
            for result in student_results.search_results
        }
        scores: dict[int, list[float]] = {
            k: [] for k in (1, 3, 5, 10)
        }

        for question in tqdm(dataset.rag_questions, desc="Evaluating"):
            if not isinstance(question, AnsweredQuestion):
                continue
            result = student_by_id.get(question.question_id)
            retrieved_sources = (
                [source.model_dump() for source in result.retrieved_sources]
                if result is not None else []
            )
            correct_sources = [
                source.model_dump() for source in question.sources
            ]
            for k in scores:
                scores[k].append(
                    compute_recall(correct_sources, retrieved_sources, k)
                )

        print("Evaluation Results")
        print("=" * 40)
        for k, question_scores in scores.items():
            average = sum(question_scores) / len(question_scores)
            print(f"Recall@{k}: {average:.3f}")
