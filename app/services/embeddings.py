from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from pathlib import Path
from app.services.chunking import create_chunks
from app.services.pdf_ingestion import (
    pdf_extractor,
    extract_pdf,
    calculate_document_id,
)
from functools import lru_cache



DB_NAME = str(Path(__file__).parent.parent.parent / "vector_db")
COLLECTION_NAME = "research_papers"


@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )


def create_embeddings(
    chunks: list[dict],
    vectorstore: Chroma | None = None,
    check_existing: bool = True,
) -> Chroma:

    if not chunks:
        raise ValueError("Cannot create embeddings: chunks list is empty.")

    if vectorstore is None:
        vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=get_embeddings(),
            persist_directory=DB_NAME,
        )

    documents = {}

    for chunk in chunks:
        document_id = chunk["document_id"]
        documents.setdefault(document_id, {})[chunk["chunk_id"]] = chunk

    total_stored = 0
    total_skipped = 0

    for document_id, chunk_map in documents.items():
        document_chunks = list(chunk_map.values())

        # Check only when requested.
        if check_existing:
            existing = vectorstore.get(
                where={"document_id": document_id},
                limit=1,
            )

            if existing["ids"]:
                total_skipped += 1
                print(f"Already indexed: {document_chunks[0]['source']}")
                continue

        texts = [chunk["chunk_text"] for chunk in document_chunks]

        metadatas = []

        for chunk in document_chunks:
            metadata = {
                "source": chunk["source"],
                "type": chunk["type"],
                "document_id": chunk["document_id"],
                "element_index": chunk["element_index"],
            }

            if chunk.get("page_number") is not None:
                metadata["page_number"] = chunk["page_number"]

            metadatas.append(metadata)

        ids = [chunk["chunk_id"] for chunk in document_chunks]

        vectorstore.add_texts(
            texts=texts,
            metadatas=metadatas,
            ids=ids,
        )

        total_stored += len(document_chunks)

        print(
            f"Indexed {len(document_chunks)} chunks "
            f"from {document_chunks[0]['source']}."
        )

    print(f"Total new chunks stored: {total_stored}")
    print(f"Documents skipped: {total_skipped}")

    return vectorstore


def index_uploaded_pdfs(pdf_paths: list[Path]) -> list[dict]:
    """Extract and index multiple PDFs independently."""

    results = []

    # Open ChromaDB once and reuse it for all uploaded PDFs.
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=DB_NAME,
    )

    for pdf_path in pdf_paths:
        try:
            # Calculate the document ID once.
            document_id = calculate_document_id(pdf_path)

            # Skip PDFs that are already indexed.
            existing = vectorstore.get(
                where={"document_id": document_id},
                limit=1,
            )

            if existing["ids"]:
                results.append({
                    "source": pdf_path.name,
                    "status": "already_indexed",
                    "chunks_added": 0,
                })
                continue

            # Pass the existing ID to avoid calculating it again.
            documents = extract_pdf(
                pdf_path,
                document_id=document_id,
            )

            chunks = create_chunks(documents)

            if not chunks:
                results.append({
                    "source": pdf_path.name,
                    "status": "no_content",
                    "chunks_added": 0,
                })
                continue

            # Reuse the same Chroma connection.
            # No second duplicate check is needed.
            create_embeddings(
                chunks,
                vectorstore=vectorstore,
                check_existing=False,
            )

            results.append({
                "source": pdf_path.name,
                "status": "indexed",
                "chunks_added": len(chunks),
            })

        except Exception as exc:
            results.append({
                "source": pdf_path.name,
                "status": "failed",
                "error": str(exc),
            })

    return results

if __name__ == "__main__":
    DATA_DIR = Path(__file__).parent.parent.parent / "data"

    documents = pdf_extractor(data_dir=DATA_DIR)

    print(f"Extracted {len(documents)} documents")

    chunks = create_chunks(documents)

    print(f"Created {len(chunks)} chunks")

    vectorstore = create_embeddings(chunks)

    print("Embedding pipeline completed successfully!")