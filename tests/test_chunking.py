
from app.services.chunking import create_chunks


def test_creates_chunks_and_preserves_metadata():
    documents = [
        {
            "document_id": "paper-hash-1",
            "element_index": 0,
            "source": "yolo.pdf",
            "text": "A " * 500,
            "type": "NarrativeText",
            "page_number": 3,
            "table_html": None,
        }
    ]

    chunks = create_chunks(documents)

    assert len(chunks) > 1

    assert chunks[0]["source"] == "yolo.pdf"
    assert chunks[0]["type"] == "NarrativeText"
    assert chunks[0]["page_number"] == 3
    assert chunks[0]["document_id"] == "paper-hash-1"
    assert chunks[0]["element_index"] == 0
    assert chunks[0]["chunk_id"] == "paper-hash-1_0_0"


def test_empty_input_returns_empty_list():
    assert create_chunks([]) == []


def test_preserves_table_html():
    html = "<table><tr><td>YOLO</td></tr></table>"

    documents = [
        {
            "document_id": "paper-hash-1",
            "element_index": 0,
            "source": "yolo.pdf",
            "text": "YOLO results",
            "type": "Table",
            "page_number": 5,
            "table_html": html,
        }
    ]

    chunks = create_chunks(documents)

    assert chunks[0]["table_html"] == html


def test_chunk_ids_are_unique_across_multiple_papers():
    documents = [
        {
            "document_id": "paper-hash-1",
            "element_index": 0,
            "source": "paper_A.pdf",
            "text": "Aerial object detection using YOLO.",
            "type": "NarrativeText",
            "page_number": 1,
            "table_html": None,
        },
        {
            "document_id": "paper-hash-2",
            "element_index": 0,
            "source": "paper_B.pdf",
            "text": "Transfer learning for object detection.",
            "type": "NarrativeText",
            "page_number": 1,
            "table_html": None,
        },
    ]

    chunks = create_chunks(documents)

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))
    assert chunks[0]["chunk_id"].startswith("paper-hash-1_")
    assert chunks[1]["chunk_id"].startswith("paper-hash-2_")
