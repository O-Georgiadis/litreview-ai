from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from pathlib import Path
from app.services.chunking import create_chunks
from app.services.pdf_ingestion import pdf_extractor
import os
from functools import lru_cache



DB_NAME = str(Path(__file__).parent.parent.parent / "vector_db")
COLLECTION_NAME = "research_papers"

# embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

def create_embeddings(chunks: list[dict])->Chroma:
    if not chunks:
        raise ValueError("Cannot create embeddings: chunks list is empty.")
    
    # if os.path.exists(DB_NAME):
    #     Chroma(persist_directory=DB_NAME, embedding_function=embeddings).delete_collection()

    texts = [chunk["chunk_text"] for chunk in chunks]

    metadatas = []
    for chunk in chunks:
        metadata = {
            "source" : chunk["source"],
            "type" : chunk["type"],
        }

        if chunk.get("page_number") is not None:
            metadata["page_number"] = chunk["page_number"]

        metadatas.append(metadata)

    ids = [chunk["chunk_id"] for chunk in chunks]

    # save everything to ChromaDB
    vectorstore = Chroma.from_texts(
        texts=texts,
        embedding=get_embeddings(),
        metadatas=metadatas,
        ids=ids,
        collection_name=COLLECTION_NAME,
        persist_directory=DB_NAME
    )

    print(f"Stored {len(chunks)} chunks in ChromaDB.")

    # collection = vectorstore._chroma_collection
    # count = collection.count()
    # sample_embedding = collection.get(limit=1, include=["embeddings"])["embeddings"][0]
    # dimensions = len(sample_embedding)
    # print(f"There are {count:,} vectors with {dimensions:,} dimensions in the vector store")

    return vectorstore



if __name__ == "__main__":
    DATA_DIR = Path(__file__).parent.parent.parent / "data"

    documents = pdf_extractor(data_dir=DATA_DIR)

    print(f"Extracted {len(documents)} documents")

    chunks = create_chunks(documents)

    print(f"Created {len(chunks)} chunks")

    vectorstore = create_embeddings(chunks)

    print("Embedding pipeline completed successfully!")