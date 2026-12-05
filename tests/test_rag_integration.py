import pytest
from app.services import answering, embeddings


@pytest.mark.integration
def test_full_rag_pipeline_with_real_chromadb_and_llm(
    tmp_path,
    monkeypatch,
):
    # Use a temporary database instead of the project's real vector_db.
    test_db_path = tmp_path / "test_vector_db"

    monkeypatch.setattr(
        embeddings,
        "DB_NAME",
        str(test_db_path),
    )

    # Prepare two sample chunks.
    chunks = [
        {
            "chunk_id": "paper_1_chunk_1",
            "document_id": "paper_1",
            "element_index": 0,
            "chunk_text": (
                "The proposed aerial object detection model "
                "was evaluated using the DOTA dataset."
            ),
            "source": "aerial_detection_paper.pdf",
            "type": "NarrativeText",
            "page_number": 4,
        },
        {
            "chunk_id": "paper_2_chunk_1",
            "document_id": "paper_2",
            "element_index": 0,
            "chunk_text": (
                "The image classification experiments "
                "were conducted using the CIFAR-10 dataset."
            ),
            "source": "image_classification_paper.pdf",
            "type": "NarrativeText",
            "page_number": 6,
        },
    ]

    # Generate real embeddings and store them in temporary ChromaDB.
    vectorstore = embeddings.create_embeddings(chunks)

    assert vectorstore is not None

    # Perform actual similarity search using ChromaDB.
    query = "Which dataset was used for aerial object detection?"

    retrieved_chunks = answering.retrieve_chunks(
        query=query,
        k=1,
    )

    assert len(retrieved_chunks) == 1
    assert retrieved_chunks[0]["source"] == "aerial_detection_paper.pdf"
    assert retrieved_chunks[0]["page_number"] == 4
    assert "DOTA" in retrieved_chunks[0]["chunk_text"]

    # Generate an answer using the real OpenAI model.
    response = answering.generate_answer(
        query=query,
        k=1,
    )

    # Verify the structured response.
    assert response.answer
    assert response.not_found is False
    assert "DOTA" in response.answer.upper()

    # Verify the citation.
    assert any(
        citation.source == "aerial_detection_paper.pdf"
        and citation.page_number == 4
        for citation in response.sources
    )
