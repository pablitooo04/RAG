VENV = .venv
DATA = data
MYPY_FLAGS = \
	--warn-return-any			\
	--warn-unused-ignores		\
	--ignore-missing-imports	\
	--disallow-untyped-defs		\
	--check-untyped-defs		\

install:
	uv sync

run: install
	uv run python -m src

recall_code:
	uv run -m src search_dataset data/datasets_public/public/UnansweredQuestions/dataset_code_public.json
	./moulinette-ubuntu evaluate_student_search_results data/output/search_results/dataset_code_public.json --dataset_path data/datasets_public/public/AnsweredQuestions/dataset_code_public.json

recall_docs:
 
	uv run -m src search_dataset data/datasets_public/public/UnansweredQuestions/dataset_docs_public.json
	./moulinette-ubuntu evaluate_student_search_results data/output/search_results/dataset_docs_public.json --dataset_path data/datasets_public/public/AnsweredQuestions/dataset_docs_public.json

extract:
	mkdir -p data
	mkdir -p data/raw
	unzip -n zip/vllm-0.10.1.zip -d data/raw
	unzip -n zip/datasets_public.zip -d data/
	@echo Files successfully extracted in data/

debug:
	uv run python -m pdb src/__main__.py

clean:
	find . -type d -name "__pycache__" -exec rm -r {} +
	rm -rf .mypy_cache .pytest_cache
	rm -rf $(VENV)
	rm -rf data
	uv clean
	@echo Project successfully clean !

lint: install
	uv run flake8 src
	uv run mypy src

lint-strict:
	uv run flake8 src
	uv run mypy src --strict