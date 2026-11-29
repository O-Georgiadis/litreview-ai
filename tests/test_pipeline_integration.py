
import shutil

import pytest

from app.services import embeddings as embedding_service
from app.services.chunking import create_chunks
from app.services.pdf_ingestion import DATA_PATH, pdf_extractor


@pytest.mark.integration
def test_real_pdf_to_persistent_chroma_pipeline(tmp_path, monkeypatch):
    # Find a real PDF in the project's data directory.
    pdf_files = sorted(
        file for file in DATA_PATH.iterdir()
        if file.is_file() and file.suffix.lower() == ".pdf"
    )

    assert pdf_files, f"No PDF files found in {DATA_PATH}"

    # Copy one PDF into an isolated temporary input directory.
    sample_pdf = pdf_files[0]
    input_dir = tmp_path / "input_pdfs"
    input_dir.mkdir()

    shutil.copy2(sample_pdf, input_dir / sample_pdf.name)

    print(f"\nTesting PDF: {sample_pdf.name}")

    # 1. Real PDF extraction
    documents = pdf_extractor(input_dir)

    assert documents, "PDF extraction returned no documents."

    print(f"Extracted elements: {len(documents)}")

    # 2. Real chunking
    chunks = create_chunks(documents)

    assert chunks, "Chunking returned no chunks."

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids)), (
        "Chunk IDs must be unique."
    )

    print(f"Created chunks: {len(chunks)}")

    # 3. Use a temporary database instead of the real vector_db.
    test_db_path = tmp_path / "test_vector_db"

    monkeypatch.setattr(
        embedding_service,
        "DB_NAME",
        test_db_path,
    )

    # 4. Generate real embeddings and store them in ChromaDB.
    vectorstore = embedding_service.create_embeddings(chunks)

    stored = vectorstore.get(
        include=["documents", "metadatas"]
    )

    assert len(stored["ids"]) == len(chunks)

    # 5. Verify IDs, text and metadata.
    stored_records = {
        chunk_id: {
            "text": text,
            "metadata": metadata,
        }
        for chunk_id, text, metadata in zip(
            stored["ids"],
            stored["documents"],
            stored["metadatas"],
        )
    }

    assert set(stored_records) == set(chunk_ids)

    for chunk in chunks:
        record = stored_records[chunk["chunk_id"]]

        assert record["text"] == chunk["chunk_text"]
        assert record["metadata"]["source"] == chunk["source"]
        assert record["metadata"]["type"] == chunk["type"]

        if chunk["page_number"] is not None:
            assert (
                record["metadata"]["page_number"]
                == chunk["page_number"]
            )

    # 6. Reopen the database and verify persistence.
    reopened_store = embedding_service.Chroma(
        collection_name=embedding_service.COLLECTION_NAME,
        embedding_function=embedding_service.get_embeddings(),
        persist_directory=str(test_db_path),
    )

    persisted_records = reopened_store.get(
        include=["documents", "metadatas"]
    )

    assert set(persisted_records["ids"]) == set(chunk_ids)

    print("All pipeline integration checks passed.")
