
import pytest

from app.schemas import AnswerResponse
from app.services import answering


@pytest.mark.integration
def test_generate_answer_with_real_llm(monkeypatch):
    chunks = [
        {
            "chunk_text": (
                "The proposed object detection model "
                "was evaluated on the DOTA dataset."
            ),
            "source": "paper_1.pdf",
            "type": "NarrativeText",
            "page_number": 4,
        }
    ]

    # Mock retrieval, but keep the real LLM.
    monkeypatch.setattr(
        answering,
        "retrieve_chunks",
        lambda query, k: chunks,
    )

    response = answering.generate_answer(
        query="Which dataset was used?",
        k=1,
    )

    assert isinstance(response, AnswerResponse)
    assert response.answer
    assert response.not_found is False

    assert any(
        source.source == "paper_1.pdf"
        and source.page_number == 4
        for source in response.sources
    )
