
from app.services.chunking import create_chunks


def test_creates_chunks_and_preserves_metadata():
    documents = [
        {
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
    assert chunks[0]["chunk_id"] == "0_0"


def test_empty_input_returns_empty_list():
    assert create_chunks([]) == []


def test_preserves_table_html():
    html = "<table><tr><td>YOLO</td></tr></table>"

    documents = [
        {
            "source": "yolo.pdf",
            "text": "YOLO results",
            "type": "Table",
            "page_number": 5,
            "table_html": html,
        }
    ]

    chunks = create_chunks(documents)

    assert chunks[0]["table_html"] == html
