import uuid
from typing import List

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """Minimal reference to a location in a source file."""

    file_path: str
    first_character_index: int
    last_character_index: int


class IndexedChunk(MinimalSource):
    """A source span and its text as stored in the search index."""

    content: str


class RetrievedSource(MinimalSource):
    """A retrieved source with the text and score used by generation."""

    content: str
    score: float


class UnansweredQuestion(BaseModel):
    """A question without a known answer yet."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its ground truth sources and answer."""

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of RAG questions, answered or not."""

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Search results for a single question, without an answer."""

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Search results for a single question, with a generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """A full set of search results for a dataset."""

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """A full set of search results and answers for a dataset."""

    search_results: List[MinimalAnswer]
    k: int


if __name__ == "__main__":
    source = MinimalSource(
        file_path="vllm/entrypoints/openai/api_server.py",
        first_character_index=267,
        last_character_index=400,
    )
    print(source)

    question = AnsweredQuestion(
        question="How to configure OpenAI server?",
        sources=[source],
        answer="You configure it via...",
    )
    print(question)
    print("Auto-generated ID:", question.question_id)
