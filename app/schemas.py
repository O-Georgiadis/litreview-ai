from pydantic import BaseModel, Field

class SourceCitation(BaseModel):
    """Reference to a source paper and the page supporting the answer."""

    source: str
    page_number: int | None = None


class AnswerResponse(BaseModel):
    """Structured response returned by the RAG assistant."""

    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    not_found: bool = False
