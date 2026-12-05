
# LitReview AI

An AI-powered research assistant designed to help researchers explore academic papers, retrieve relevant information, and generate answers grounded in scientific literature.

The project uses Retrieval-Augmented Generation (RAG) to answer questions based on indexed research papers, with source and page references.

## Current Features

- PDF extraction using Unstructured with high-resolution layout analysis.
- Extraction of text elements and page-level metadata.
- Text chunking with overlapping sections.
- Local embeddings using `all-MiniLM-L6-v2`.
- Persistent vector storage using ChromaDB.
- Semantic retrieval of relevant paper excerpts.
- Answer generation using OpenAI models.
- Structured responses using Pydantic, including source citations and page numbers.
- Unit and integration tests.

## Project Architecture

```text
litreview-ai/
├── app/
│   ├── services/
│   │   ├── pdf_ingestion.py
│   │   ├── chunking.py
│   │   ├── embeddings.py
│   │   ├── retrieval.py
│   │   └── answering.py
│   └── schemas.py
├── scripts/
│   └── inspect_pdf_ingestion.py
├── tests/
├── data/
├── vector_db/
├── requirements.txt
├── pytest.ini
├── .env.example
└── README.md
```

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd litreview-ai
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configuration

Create your local environment file:

```bash
cp .env.example .env
```

Add your OpenAI API key to `.env`:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

Never commit your actual `.env` file or API key.

## Adding Research Papers

Create the data directory if it does not exist:

```bash
mkdir -p data
```

Place your PDF research papers inside `data/`.

The directory is excluded from Git, so research papers are not uploaded to the repository.

## Running the Ingestion Pipeline

Run:

```bash
python -m app.services.embeddings
```

This executes the current pipeline:

1. Extract PDF elements and metadata.
2. Split extracted text into chunks.
3. Generate embeddings.
4. Store chunks and metadata in persistent ChromaDB.

The vector database is stored locally in `vector_db/`.

## Testing

Run unit tests:

```bash
python -m pytest tests/ -v -m "not integration"
```

Run the complete test suite:

```bash
python -m pytest tests/ -v
```

Integration tests may require local PDF files, an initialized embedding model, and a valid OpenAI API key.

## Current Limitations

- Multi-column PDF reading order requires visual verification.
- Table extraction is imperfect and may require manual verification.
- Retrieved information and generated citations should be checked against the original papers.
- The project is currently focused on the backend RAG pipeline. The user interface and deployment are planned next.

## Future Development

- Interactive Gradio interface.
- Deployment on Hugging Face Spaces.
- Structured extraction of experimental results and paper characteristics.
- Cross-paper comparisons.
- Retrieval and answer-quality evaluation.
- Comparison of embedding models and retrieval configurations.
