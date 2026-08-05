from pathlib import Path

from langchain_text_splitters import (
    Language,
    RecursiveCharacterTextSplitter,
)


def find_files_to_chunk(repo_path: str) -> list[str]:
    """Return the list of files to chunk.

    Only non-empty Python, Markdown and text files are returned. Files inside
    excluded directories are ignored.

    Args:
        repo_path: Path to the repository.

    Returns:
        A list of file paths to chunk.

    Raises:
        OSError: If a file cannot be accessed while checking its metadata.
    """
    repo = Path(repo_path)
    excluded_dirs = {"__pycache__", ".git", "tests", "build", "dist", ".venv"}

    files = []
    for path in repo.rglob("*"):
        if path.suffix not in (".py", ".md", ".txt"):
            continue
        if any(part in excluded_dirs for part in path.parts):
            continue
        if path.stat().st_size == 0:
            continue
        files.append(str(path))

    return files


class Chunker:
    """Split a file into chunks and record their positions."""

    def __init__(self, file_path: str):
        """Initialize the chunker.

        Args:
            file_path: Path to the file to chunk.

        Raises:
            OSError: If the file cannot be read.
        """
        self.file_path = file_path

        self.max_chunk_size = 2000
        self.chunk_overlap = 200
        self.content = Path(file_path).read_text(
            encoding="utf-8",
            errors="ignore",
        )

        self.chunks = self._chunking()
        self.results = self._find_indexes()

    def _get_splitter(self) -> RecursiveCharacterTextSplitter:
        """Create the appropriate text splitter.

        Returns:
            A configured RecursiveCharacterTextSplitter.
        """
        if self.file_path.endswith(".py"):
            language = Language.PYTHON
        elif self.file_path.endswith(".md"):
            language = Language.MARKDOWN
        else:
            language = None

        if language:
            return RecursiveCharacterTextSplitter.from_language(
                language=language,
                chunk_size=self.max_chunk_size,
                chunk_overlap=self.chunk_overlap,
            )

        return RecursiveCharacterTextSplitter(
            chunk_size=self.max_chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

    def _find_indexes(self) -> list[dict[str, object]]:
        """Compute the character positions of each chunk.

        Returns:
            A list of dictionaries containing the file path, chunk content and
            character offsets.
        """
        results = []
        cursor = 0

        for chunk_text in self.chunks:
            start = self.content.index(chunk_text, cursor)
            end = start + len(chunk_text)

            results.append(
                {
                    "file_path": self.file_path,
                    "first_character_index": start,
                    "last_character_index": end,
                    "content": chunk_text,
                }
            )

            cursor = start

        return results

    def _chunking(self) -> list[str]:
        """Split the file content into chunks.

        Returns:
            A list of text chunks.
        """
        splitter = self._get_splitter()
        return splitter.split_text(self.content)

    def get_chunks(self) -> list[dict[str, object]]:
        """Return the computed chunks.

        Returns:
            A list of dictionaries describing each chunk.
        """
        return self.results

def get_all_chunks(repository_path: str) -> list[dict[str, object]]:
    """Extract chunks from all supported files in a repository.

    Each supported file is read, split into chunks, and its chunk metadata is
    collected into a single list. Files that cannot be read are skipped.

    Args:
        repository_path: Path to the repository to process.

    Returns:
        A list of dictionaries containing the metadata and content of every
        extracted chunk.
    """
    files: list[str] = find_files_to_chunk(repository_path)
    processed: int = 0
    chunks: list[dict[str, object]] = []

    for file in files:
        try:
            chunksfiles = Chunker(file).get_chunks()
            chunks.extend(chunksfiles)
        except OSError:
            print(f"[WARNING]: {file} could not be read")
        else:
            processed += 1

    print(f"Processed {processed}/{len(files)} files for {len(chunks)} chunks")
    return chunks

# === TEST ===

if __name__ == "__main__":
    repo = "data/raw/vllm-0.10.1/"

    get_all_chunks(repo)