
from app.services import embeddings as embedding_service


def sample_chunks():
    return [
        {
            "chunk_id": "0_0",
            "chunk_text": "YOLO is a real-time object detector.",
            "source": "yolo.pdf",
            "type": "NarrativeText",
            "page_number": 2,
        },
        {
            "chunk_id": "0_1",
            "chunk_text": "The model predicts bounding boxes.",
            "source": "yolo.pdf",
            "type": "NarrativeText",
            "page_number": 3,
        },
    ]


def test_creates_embeddings_and_preserves_data(monkeypatch):
    chunks = sample_chunks()

    fake_embedding = object()
    fake_vectorstore = object()
    captured = {}

    monkeypatch.setattr(
        embedding_service,
        "get_embeddings",
        lambda: fake_embedding,
    )

    def fake_from_texts(**kwargs):
        captured.update(kwargs)
        return fake_vectorstore

    monkeypatch.setattr(
        embedding_service.Chroma,
        "from_texts",
        fake_from_texts,
    )

    result = embedding_service.create_embeddings(chunks)

    assert result is fake_vectorstore

    assert captured["texts"] == [
        chunk["chunk_text"] for chunk in chunks
    ]

    assert captured["ids"] == ["0_0", "0_1"]

    assert captured["metadatas"] == [
        {
            "source": "yolo.pdf",
            "type": "NarrativeText",
            "page_number": 2,
        },
        {
            "source": "yolo.pdf",
            "type": "NarrativeText",
            "page_number": 3,
        },
    ]

    assert captured["embedding"] is fake_embedding
    assert captured["collection_name"] == "research_papers"


def test_handles_missing_page_number(monkeypatch):
    chunks = [
        {
            "chunk_id": "0_0",
            "chunk_text": "Some extracted text.",
            "source": "paper.pdf",
            "type": "NarrativeText",
            "page_number": None,
        }
    ]

    captured = {}

    monkeypatch.setattr(
        embedding_service,
        "get_embeddings",
        lambda: object(),
    )

    def fake_from_texts(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        embedding_service.Chroma,
        "from_texts",
        fake_from_texts,
    )

    embedding_service.create_embeddings(chunks)

    assert captured["metadatas"] == [
        {
            "source": "paper.pdf",
            "type": "NarrativeText",
        }
    ]


def test_empty_chunks_raise_value_error():
    import pytest

    with pytest.raises(ValueError, match="chunks list is empty"):
        embedding_service.create_embeddings([])
