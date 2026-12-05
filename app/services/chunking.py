from langchain_text_splitters import RecursiveCharacterTextSplitter

def create_chunks(all_documents: list[dict]) -> list[dict]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        length_function=len
    )

    chunks = []
    for doc in all_documents:
        text_chunks = text_splitter.split_text(doc["text"])

        document_id = doc["document_id"]
        element_index = doc["element_index"]

        for chunk_index, chunk in enumerate(text_chunks):
            chunks.append({
                "chunk_id": f"{document_id}_{element_index}_{chunk_index}",
                "document_id": document_id,
                "element_index": element_index,
                "chunk_text": chunk,
                "source": doc["source"],
                "type": doc["type"],
                "page_number": doc["page_number"],
                "table_html": doc["table_html"],
            })
    return chunks 