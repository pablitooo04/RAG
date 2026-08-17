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
	uv run python main.py

debug:
	uv run python -m pdb main.py

clean:
	find . -type d -name "__pycache__" -exec rm -r {} +
	rm -rf .mypy_cache .pytest_cache
	rm -rf $(VENV)
	rm -rf data/processed
	rm -rf data/raw/vllm-0.10.1
	@echo Project successfully clean !

lint: install
	uv run flake8 . --exclude=$(VENV),$(DATA)
	uv run mypy . --exclude '(^\.venv/|^data/)'

lint-strict:
	uv run flake8 . --exclude=$(VENV),$(DATA)
	uv run mypy . --strict --exclude '(^\.venv/|^data/)'