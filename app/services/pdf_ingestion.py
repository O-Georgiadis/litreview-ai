from unstructured.partition.pdf import partition_pdf
from pathlib import Path
import hashlib


DATA_PATH = Path(__file__).parent.parent.parent / "data"

# Categories often safe to skip in academic papers
IGNORED_CATEGORIES = {"Header", "Footer", "PageBreak"}


def calculate_document_id(pdf_path: Path) -> str:
    """Calculate a SHA-256 identifier from PDF contents."""

    sha256 = hashlib.sha256()

    with pdf_path.open("rb") as pdf_file:
        for block in iter(lambda: pdf_file.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def extract_pdf(
        pdf_path: Path,
         document_id: str | None = None 
) -> list[dict]:
    """Extract text and metadata from a single PDF."""

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if not pdf_path.is_file():
        raise ValueError(f"Path is not a file: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"File is not a PDF: {pdf_path}")

    if document_id is None:
        document_id = calculate_document_id(pdf_path)

    elements = partition_pdf(
        filename=str(pdf_path),
        strategy="hi_res",
        hi_res_model_name="yolox",
        infer_table_structure=True,    # Extracts HTML for tables
        languages=["eng"]
    )

    documents = []

    for element_index, el in enumerate(elements):
        if not el.text or el.category in IGNORED_CATEGORIES:
            continue

        documents.append({
            "document_id": document_id,
            "element_index": element_index,
            "source": pdf_path.name,
            "text": el.text,
            "type": el.category,
            "page_number": getattr(el.metadata, "page_number", None),
            "table_html": getattr(el.metadata, "text_as_html", None),
        })

    return documents


def pdf_extractor(data_dir: Path) -> list[dict]:
    """Extract text and metadata from all PDFs in a directory."""

    if not data_dir.exists():
        raise FileNotFoundError(f"Directory not found: {data_dir}")

    if not data_dir.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {data_dir}")
    
    pdf_files = sorted(
        file for file in data_dir.iterdir()
        if file.is_file() and file.suffix.lower() == ".pdf"
    )

    all_documents = []

    for pdf_file in pdf_files:
        all_documents.extend(extract_pdf(pdf_file))

    return all_documents
