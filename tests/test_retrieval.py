
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DB_NAME = "vector_db"
COLLECTION_NAME = "research_papers"

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=DB_NAME,
    embedding_function=embeddings
)

queries = [
    "What architecture does YOLO use for object detection?",
    "How does YOLO predict bounding boxes?",
    "What are the limitations of YOLO?",
    "How does YOLO compare with R-CNN?",
    "What datasets were used to evaluate YOLO?"
]

for query in queries:
    print(f"\n\nQUERY: {query}")
    print("=" * 60)

    results = vectorstore.similarity_search_with_score(
        query,
        k=3
    )

    for doc, score in results:
        print(f"\nDistance: {score:.4f}")
        print(f"Source: {doc.metadata.get('source')}")
        print(f"Page: {doc.metadata.get('page_number')}")
        print(f"Content: {doc.page_content[:300]}")