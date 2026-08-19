from search import Search

import json


def compute_overlap_ratio(
    retrieved: dict[str, object],
    correct: dict[str, object],
) -> float:
    """Compute the overlap ratio between a retrieved source and a correct one.

    The ratio is the length of the character intersection divided by the
    length of the correct (ground truth) source. Sources from different
    files never overlap.

    Args:
        retrieved: A source with file_path, first_character_index and
            last_character_index.
        correct: The ground truth source to compare against.

    Returns:
        A ratio between 0.0 (no overlap) and 1.0 (full coverage).
    """
    if retrieved["file_path"] != correct["file_path"]:
        return 0.0

    r_start = int(retrieved["first_character_index"])
    r_end = int(retrieved["last_character_index"])
    c_start = int(correct["first_character_index"])
    c_end = int(correct["last_character_index"])

    intersection_start = max(r_start, c_start)
    intersection_end = min(r_end, c_end)
    intersection_length = max(0, intersection_end - intersection_start)

    correct_length = c_end - c_start
    if correct_length <= 0:
        return 0.0

    return intersection_length / correct_length


def is_source_found(
    correct_source: dict[str, object],
    retrieved_sources: list[dict[str, object]]
) -> bool:
    """Check if a correct source was found among the retrieved sources.

    Args:
        correct_source: A ground truth source.
        retrieved_sources: The sources returned by the search system.
        threshold: Minimum overlap ratio to consider the source found.

    Returns:
        True if at least one retrieved source overlaps enough.
    """
    for retrieved in retrieved_sources:
        if compute_overlap_ratio(retrieved, correct_source) >= 0.05:
            return True
    return False


def compute_recall(
    correct_sources: list[dict[str, object]],
    retrieved_sources: list[dict[str, object]],
    k: int,
    threshold: float = 0.05,
) -> float:
    """Compute recall@k for a single question.

    Args:
        correct_sources: Ground truth sources for the question.
        retrieved_sources: Sources returned by the search system, ordered
            by relevance (most relevant first).
        k: Number of top results to consider.
        threshold: Minimum overlap ratio to consider a source found.

    Returns:
        The recall@k score for this question.
    """
    if not correct_sources:
        return 0.0

    top_k = retrieved_sources[:k]

    found = sum(
        1 for c in correct_sources
        if is_source_found(c, top_k)
    )
    return found / len(correct_sources)


def load_dataset(dataset_path: str) -> list[dict[str, object]]:
    """Load a dataset of answered questions.

    Args:
        dataset_path: Path to the dataset JSON file.

    Returns:
        The list of questions with their ground truth sources.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)
    return data["rag_questions"]


def evaluate_dataset(
    dataset_path: str,
    searcher: Search,
    k_values: list[int] = [1, 3, 5, 10],
) -> dict[int, float]:
    """Evaluate retrieval quality on a full dataset.

    Args:
        dataset_path: Path to the dataset JSON file.
        searcher: A loaded Search instance.
        k_values: The k values to compute recall for.

    Returns:
        A dictionary mapping each k to its average recall score.
    """
    questions = load_dataset(dataset_path)

    scores: dict[int, list[float]] = {k: [] for k in k_values}

    for question in questions:
        query = question["question"]
        correct_sources = question["sources"]

        retrieved_sources = searcher.search(query, k=max(k_values))

        for k in k_values:
            recall = compute_recall(correct_sources, retrieved_sources, k)
            scores[k].append(recall)

    return {k: sum(v) / len(v) for k, v in scores.items()}


def find_rank_of_correct_answer(
    correct_sources: list[dict[str, object]],
    retrieved_sources: list[dict[str, object]],
    threshold: float = 0.05,
) -> int | None:
    """Find the rank (1-indexed) at which a correct source is first found.

    Returns:
        The rank of the first match,
        or None if never found in retrieved_sources.
    """
    for rank, retrieved in enumerate(retrieved_sources, start=1):
        for correct in correct_sources:
            if compute_overlap_ratio(retrieved, correct) >= threshold:
                return rank
    return None


if __name__ == "__main__":
    searcher = Search()
    searcher.load()

    results = evaluate_dataset("data/datasets/AnsweredQuestions/dataset_docs_private.json", searcher) # Noqa

    print("Evaluation Results")
    print("=" * 40)
    for k, score in results.items():
        print(f"Recall@{k}: {score:.3f}")
