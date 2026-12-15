*This project has been created as part of the 42 curriculum by pdauga.*

# RAG against the machine

## Description

This project builds a Retrieval-Augmented Generation (RAG) system over the vLLM 0.10.1 codebase. It indexes source files, retrieves relevant passages for a question, and uses the local `Qwen/Qwen3-0.6B` model to generate an answer grounded in those passages.

## Architecture

1. **Indexing:** `Chunker` reads Python, Markdown, and text files and creates source spans. `Indexer` tokenizes the chunks and persists a BM25 index and Pydantic-validated chunk data under `data/processed/`.
2. **Retrieval:** `Search` loads the index, ranks chunks for a query, and returns typed source results with paths, character offsets, content, and scores.
3. **Generation:** `Generator` formats retrieved passages as context and asks Qwen to answer using that context. `answer_dataset` writes validated answer results as JSON.
4. **Evaluation:** `evaluate` compares retrieved source spans with the ground-truth spans using Recall@k and an IoU threshold of 0.05.

Pydantic models validate datasets, indexed chunks, retrieved sources, and search or answer outputs. Indexer, search, and generation services are regular Python classes.

## Chunking strategy

Python files use LangChain's Python-aware recursive splitter. Markdown files use its Markdown-aware splitter; text files use the generic recursive splitter. The default maximum chunk size is 2,000 characters, with up to 200 characters of overlap. The CLI accepts smaller chunk sizes but rejects values above 2,000. Each chunk retains its corpus-relative file path and character offsets for evaluation and citation.

## Retrieval method

The project uses lexical BM25 ranking through `bm25s`. Both corpus and queries are tokenized with English stop words. Retrieved chunks are ordered by BM25 score; no semantic embedding or hybrid ranking is used.

## Design decisions

- BM25 provides a lightweight lexical index for both identifier matches and natural-language terms.
- Language-specific splitters preserve useful Python and Markdown boundaries while respecting the evaluator's 2,000-character source limit.
- Character offsets and exact corpus paths are retained because evaluation checks file identity and span overlap.
- Qwen3-0.6B is loaded locally through Transformers and receives only the retrieved context and question.

## Performance

Recall measured on the dataset given with te subject:

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| Docs | 0.610 | 0.780 | 0.830 | 0.910 |
| Code | 0.323 | 0.455 | 0.556 | 0.596 |

Recall@5 meets the subject thresholds: 0.830 for docs (minimum 0.80) and 0.556 for code (minimum 0.50).

## Challenges

- **Challenge:** Keeping each chunk's exact file path and character offsets was necessary for source matching.
- **Solution:** I stored that metadata with the chunk and carried it through retrieval so results point back to the original code.

## Instructions

Requirements: Python 3.10+ and `uv`. The vLLM corpus and question datasets are supplied separately; place or extract them into the expected `data/` paths before running the relevant commands. Model weights are downloaded by Transformers on first generation and are not stored in this repository.

Install dependencies and build the index:

```bash
uv sync
uv run python -m src index --max_chunk_size 2000
```

Run a single search or answer:

```bash
uv run python -m src search "How is the OpenAI server configured?" --k 10
uv run python -m src answer "How is the OpenAI server configured?" --k 10
```

Search a dataset, evaluate results, and generate answers:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

The CLI also provides `index`, `search`, `search_dataset`, `answer`, `answer_dataset`, and `evaluate`. Run `uv run python -m src --help` for command help.

## Resources and AI use

- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).
- Robertson and Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019).
- [BM25S implementation and usage](https://github.com/xhluca/bm25s).
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B).
- [Pydantic documentation](https://docs.pydantic.dev/latest/).

AI assistance (ChatGPT) was used to clarify the subject requirements, and help for the writing of this README
