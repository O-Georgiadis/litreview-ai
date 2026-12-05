
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from app.services import retrieval


def test_get_vectorstore_uses_existing_configuration(monkeypatch):
    fake_embeddings = object()
    fake_vectorstore = object()
    mock_chroma = Mock(return_value=fake_vectorstore)

    monkeypatch.setattr(retrieval, "Chroma", mock_chroma)
    monkeypatch.setattr(
        retrieval.embedding_service,
        "get_embeddings",
        lambda: fake_embeddings,
    )

    result = retrieval.get_vectorstore()

    assert result is fake_vectorstore

    mock_chroma.assert_called_once_with(
        collection_name=retrieval.embedding_service.COLLECTION_NAME,
        embedding_function=fake_embeddings,
        persist_directory=retrieval.embedding_service.DB_NAME,
    )


def test_retrieve_chunks_returns_text_and_metadata(monkeypatch):
    documents = [
        Document(
            page_content="YOLO uses a single-stage detection architecture.",
            metadata={
                "source": "yolo_paper.pdf",
                "type": "NarrativeText",
                "page_number": 2,
            },
        ),
        Document(
            page_content="The model predicts bounding boxes.",
            metadata={
                "source": "yolo_paper.pdf",
                "type": "NarrativeText",
                "page_number": 3,
            },
        ),
    ]

    mock_vectorstore = Mock()
    mock_vectorstore.similarity_search.return_value = documents

    monkeypatch.setattr(
        retrieval,
        "get_vectorstore",
        lambda: mock_vectorstore,
    )

    results = retrieval.retrieve_chunks(
        query="How does YOLO work?",
        k=2,
    )

    assert len(results) == 2

    assert results[0] == {
        "chunk_text": "YOLO uses a single-stage detection architecture.",
        "source": "yolo_paper.pdf",
        "type": "NarrativeText",
        "page_number": 2,
    }

    assert results[1]["page_number"] == 3

    mock_vectorstore.similarity_search.assert_called_once_with(
        query="How does YOLO work?",
        k=2,
    )


def test_retrieve_chunks_uses_default_k(monkeypatch):
    mock_vectorstore = Mock()
    mock_vectorstore.similarity_search.return_value = []

    monkeypatch.setattr(
        retrieval,
        "get_vectorstore",
        lambda: mock_vectorstore,
    )

    retrieval.retrieve_chunks("What is YOLO?")

    mock_vectorstore.similarity_search.assert_called_once_with(
        query="What is YOLO?",
        k=4,
    )


@pytest.mark.parametrize("query", ["", " ", "\n", None, 123])
def test_retrieve_chunks_rejects_invalid_query(query):
    with pytest.raises(ValueError, match="Query must be a non-empty string"):
        retrieval.retrieve_chunks(query)


@pytest.mark.parametrize("k", [0, -1])
def test_retrieve_chunks_rejects_invalid_k(k):
    with pytest.raises(ValueError, match="k must be at least 1"):
        retrieval.retrieve_chunks(
            query="What is YOLO?",
            k=k,
        )


def test_retrieve_chunks_returns_empty_list_when_no_results(monkeypatch):
    mock_vectorstore = Mock()
    mock_vectorstore.similarity_search.return_value = []

    monkeypatch.setattr(
        retrieval,
        "get_vectorstore",
        lambda: mock_vectorstore,
    )

    results = retrieval.retrieve_chunks("What is YOLO?")

    assert results == []
