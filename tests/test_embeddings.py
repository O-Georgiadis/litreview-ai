from unittest.mock import MagicMock
import pytest
from app.services import embeddings as embedding_service


def sample_chunks():
    return [
        {
            "chunk_id": "paper-hash-1_0_0",
            "chunk_text": "YOLO is a real-time object detector.",
            "document_id": "paper-hash-1",
            "element_index": 0,
            "source": "yolo.pdf",
            "type": "NarrativeText",
            "page_number": 2,
        },
        {
            "chunk_id": "paper-hash-1_0_1",
            "chunk_text": "The model predicts bounding boxes.",
            "document_id": "paper-hash-1",
            "element_index": 0,
            "source": "yolo.pdf",
            "type": "NarrativeText",
            "page_number": None,
        },
    ]


def mock_chroma(monkeypatch, existing_ids=None):
    vectorstore = MagicMock()
    vectorstore.get.return_value = {
        "ids": existing_ids or []
    }

    monkeypatch.setattr(
        embedding_service,
        "Chroma",
        MagicMock(return_value=vectorstore),
    )

    monkeypatch.setattr(
        embedding_service,
        "get_embeddings",
        lambda: "fake_embedding",
    )

    return vectorstore


def test_creates_embeddings_and_preserves_data(monkeypatch):
    chunks = sample_chunks()
    vectorstore = mock_chroma(monkeypatch)

    result = embedding_service.create_embeddings(chunks)

    assert result is vectorstore

    vectorstore.add_texts.assert_called_once()

    added = vectorstore.add_texts.call_args.kwargs

    assert added["texts"] == [
        chunk["chunk_text"] for chunk in chunks
    ]

    assert added["ids"] == [
        chunk["chunk_id"] for chunk in chunks
    ]

    assert added["metadatas"][0] == {
        "source": "yolo.pdf",
        "type": "NarrativeText",
        "document_id": "paper-hash-1",
        "element_index": 0,
        "page_number": 2,
    }

    assert "page_number" not in added["metadatas"][1]


def test_skips_already_indexed_document(monkeypatch):
    chunks = sample_chunks()
    vectorstore = mock_chroma(
        monkeypatch,
        existing_ids=["existing_chunk"],
    )

    embedding_service.create_embeddings(chunks)

    vectorstore.add_texts.assert_not_called()


def test_indexes_new_document_without_replacing_existing(
    monkeypatch,
):
    chunks = [
        sample_chunks()[0],
        {
            "chunk_id": "paper-hash-2_0_0",
            "chunk_text": "Transfer learning for object detection.",
            "document_id": "paper-hash-2",
            "element_index": 0,
            "source": "paper_B.pdf",
            "type": "NarrativeText",
            "page_number": 5,
        },
    ]

    vectorstore = mock_chroma(monkeypatch)

    vectorstore.get.side_effect = [
        {"ids": ["existing_chunk"]},
        {"ids": []},
    ]

    embedding_service.create_embeddings(chunks)

    vectorstore.add_texts.assert_called_once()

    added = vectorstore.add_texts.call_args.kwargs

    assert added["ids"] == ["paper-hash-2_0_0"]
    assert added["texts"] == [
        "Transfer learning for object detection."
    ]


def test_empty_chunks_raise_value_error():
    with pytest.raises(ValueError, match="chunks list is empty"):
        embedding_service.create_embeddings([])


def test_index_uploaded_pdf_successfully(tmp_path, monkeypatch):
    pdf_path = tmp_path / "new_paper.pdf"
    pdf_path.write_bytes(b"fake pdf content")

    document_id = "paper-hash-1"

    # Mock the document ID calculation.
    monkeypatch.setattr(
        embedding_service,
        "calculate_document_id",
        lambda path: document_id,
    )

    # Mock PDF extraction and chunking.
    extract_mock = MagicMock(return_value=[{"document_id": document_id}])
    monkeypatch.setattr(embedding_service, "extract_pdf", extract_mock)
    monkeypatch.setattr(
        embedding_service,
        "create_chunks",
        lambda documents: sample_chunks(),
    )

    vectorstore = mock_chroma(monkeypatch)

    results = embedding_service.index_uploaded_pdfs([pdf_path])

    assert results == [{
        "source": "new_paper.pdf",
        "status": "indexed",
        "chunks_added": 2,
    }]

    extract_mock.assert_called_once_with(
        pdf_path,
        document_id=document_id,
    )

    vectorstore.add_texts.assert_called_once()
    assert vectorstore.get.call_count == 1

    # ChromaDB should only be initialized once.
    embedding_service.Chroma.assert_called_once()

def test_index_uploaded_pdf_skips_existing_document(tmp_path, monkeypatch):
    pdf_path = tmp_path / "existing_paper.pdf"
    pdf_path.write_bytes(b"fake pdf content")

    monkeypatch.setattr(
        embedding_service,
        "calculate_document_id",
        lambda path: "paper-hash-1",
    )

    extract_mock = MagicMock()
    monkeypatch.setattr(embedding_service, "extract_pdf", extract_mock)

    vectorstore = mock_chroma(
        monkeypatch,
        existing_ids=["existing_chunk"],
    )

    results = embedding_service.index_uploaded_pdfs([pdf_path])

    assert results == [{
        "source": "existing_paper.pdf",
        "status": "already_indexed",
        "chunks_added": 0,
    }]

    extract_mock.assert_not_called()
    vectorstore.add_texts.assert_not_called()
    vectorstore.get.assert_called_once()


def test_index_uploaded_pdf_handles_invalid_file(tmp_path, monkeypatch):
    invalid_file = tmp_path / "not_a_pdf.txt"
    invalid_file.write_text("This is not a PDF.")

    vectorstore = mock_chroma(monkeypatch)

    results = embedding_service.index_uploaded_pdfs([invalid_file])

    assert len(results) == 1
    assert results[0]["source"] == "not_a_pdf.txt"
    assert results[0]["status"] == "failed"
    assert "File is not a PDF" in results[0]["error"]

    vectorstore.add_texts.assert_not_called()