
from app.schemas import AnswerResponse, SourceCitation
from app.services import answering


def test_generate_answer_returns_not_found_when_no_chunks(monkeypatch):
    # Simulate retrieval returning no chunks.
    monkeypatch.setattr(
        answering,
        "retrieve_chunks",
        lambda query, k: [],
    )

    # Make sure the LLM is never called.
    class FakeLLM:
        def invoke(self, messages):
            raise AssertionError("LLM should not be called.")

    monkeypatch.setattr(answering, "structured_llm", FakeLLM())

    response = answering.generate_answer(
        query="What dataset was used?"
    )

    assert isinstance(response, AnswerResponse)
    assert response.not_found is True
    assert response.sources == []


def test_generate_answer_uses_retrieved_chunks(monkeypatch):
    retrieved_chunks = [
        {
            "chunk_text": "The proposed model was evaluated on DOTA.",
            "source": "paper_1.pdf",
            "type": "NarrativeText",
            "page_number": 4,
        },
        {
            "chunk_text": "Experiments also used the VisDrone dataset.",
            "source": "paper_2.pdf",
            "type": "NarrativeText",
            "page_number": 7,
        },
    ]

    # Simulate ChromaDB retrieval.
    monkeypatch.setattr(
        answering,
        "retrieve_chunks",
        lambda query, k: retrieved_chunks,
    )

    expected_response = AnswerResponse(
        answer="The papers use DOTA and VisDrone.",
        sources=[
            SourceCitation(source="paper_1.pdf", page_number=4),
            SourceCitation(source="paper_2.pdf", page_number=7),
        ],
        not_found=False,
    )

    captured = {}

    # Simulate the LLM response and capture its input.
    class FakeLLM:
        def invoke(self, messages):
            captured["messages"] = messages
            return expected_response

    monkeypatch.setattr(answering, "structured_llm", FakeLLM())

    response = answering.generate_answer(
        query="Which datasets were used?",
        k=2,
    )

    assert isinstance(response, AnswerResponse)
    assert response.answer == "The papers use DOTA and VisDrone."
    assert response.not_found is False

    # Check that retrieved evidence reached the LLM.
    human_message = captured["messages"][1][1]

    assert "DOTA" in human_message
    assert "VisDrone" in human_message
    assert "paper_1.pdf" in human_message
    assert "Page: 4" in human_message
    assert "paper_2.pdf" in human_message
    assert "Page: 7" in human_message


def test_generate_answer_with_context_returns_response_and_chunks(monkeypatch):
    retrieved_chunks = [
        {
            "chunk_text": "The proposed model was evaluated on DOTA.",
            "source": "paper_1.pdf",
            "type": "NarrativeText",
            "page_number": 4,
        }
    ]

    expected_response = AnswerResponse(
        answer="The model was evaluated on DOTA.",
        sources=[
            SourceCitation(source="paper_1.pdf", page_number=4)
        ],
        not_found=False,
    )

    # Mock retrieval.
    monkeypatch.setattr(
        answering,
        "retrieve_chunks",
        lambda query, k: retrieved_chunks,
    )

    # Mock the LLM.
    class FakeLLM:
        def invoke(self, messages):
            return expected_response

    monkeypatch.setattr(
        answering,
        "structured_llm",
        FakeLLM(),
    )

    response, context = answering.generate_answer_with_context(
        query="Which dataset was used?",
        k=1,
    )

    assert response == expected_response
    assert context == retrieved_chunks


def test_generate_answer_with_context_returns_empty_chunks_when_not_found(
    monkeypatch,
):
    monkeypatch.setattr(
        answering,
        "retrieve_chunks",
        lambda query, k: [],
    )

    # The LLM should not be called.
    class FakeLLM:
        def invoke(self, messages):
            raise AssertionError("LLM should not be called.")

    monkeypatch.setattr(
        answering,
        "structured_llm",
        FakeLLM(),
    )

    response, context = answering.generate_answer_with_context(
        query="Which dataset was used?",
    )

    assert isinstance(response, AnswerResponse)
    assert response.not_found is True
    assert context == []
