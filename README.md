# LitReview AI

An AI-powered research assistant designed to help researchers explore academic papers, retrieve relevant information, and generate answers grounded in scientific literature.

The application uses Retrieval-Augmented Generation (RAG) to answer questions based on indexed research papers, providing source and page references alongside generated answers.

## Features

- PDF extraction using Unstructured with high-resolution layout analysis.
- Text extraction with page-level metadata preservation.
- Text chunking with overlapping sections.
- Stable document identification using SHA-256 content hashes.
- Local semantic embeddings using `all-MiniLM-L6-v2`.
- Persistent vector storage using ChromaDB.
- Semantic retrieval of relevant paper excerpts.
- Answer generation using OpenAI models.
- Structured responses using Pydantic.
- Source citations with paper names and page numbers.
- Insufficient-evidence handling to reduce unsupported answers.
- Multiple PDF uploads through the Gradio interface.
- Individual document indexing and duplicate detection.
- Indexing status messages for successful, skipped, empty, and failed documents.
- Interactive Gradio interface with conversation history and retrieved-context display.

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
├── ui/
│   └── gradio_app.py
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
python -m pip install -r requirements.txt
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

There are two ways to add research papers to the knowledge base.

### Option 1: Using the data directory

Create the data directory if it does not exist:

```bash
mkdir -p data
```

Place your PDF research papers inside `data/`.

The directory is excluded from Git, so research papers are not uploaded to the repository.

Run the ingestion pipeline:

```bash
python -m app.services.embeddings
```

This processes all PDF files in the directory and:

1. Extracts PDF elements and metadata.
2. Calculates a SHA-256 identifier for each PDF.
3. Splits extracted text into chunks.
4. Generates embeddings.
5. Stores chunks and metadata in persistent ChromaDB.

Already-indexed documents are skipped, preventing duplicate indexing when the pipeline is run again.

### Option 2: Using the Gradio interface

Launch the application:

```bash
python -m ui.gradio_app
```

Open the local URL printed in your terminal, usually:

```text
http://127.0.0.1:7860
```

Expand the **Upload and index research papers** section.

You can then:

1. Select one or multiple PDF files.
2. Click **Index PDFs**.
3. View the indexing results for each file.

The application processes each uploaded PDF independently and reports whether it was:

- Indexed successfully, including the number of chunks added.
- Already indexed and skipped.
- Processed without producing extractable content.
- Unsuccessful due to an error.

Duplicate detection uses the PDF's content hash, so uploading the same document again does not create duplicate entries, even if its filename changes.

Uploaded PDFs are processed directly and are not automatically copied into the `data/` directory. Their extracted chunks, embeddings, and metadata are stored in the persistent ChromaDB collection.

## Vector Database

The application uses a persistent ChromaDB collection named:

```text
research_papers
```

The database is stored locally in:

```text
vector_db/
```

Document metadata includes the original PDF filename, document identifier, extracted element index, element type, and page number when available.

The vector database is excluded from Git.

## Launching the Application

After indexing your research papers, launch the Gradio interface:

```bash
python -m ui.gradio_app
```

The interface provides:

- A PDF upload and indexing section.
- A conversation panel for asking questions.
- Generated answers with source citations.
- A retrieved-context panel displaying relevant paper excerpts.
- Indexing status messages for uploaded documents.

Currently, previous conversation messages are displayed in the chat history but are not used to resolve follow-up questions. Each question is processed independently.

## Testing

Run unit tests:

```bash
python -m pytest tests/ -v -m "not integration"
```

Run the complete test suite:

```bash
python -m pytest tests/ -v
```

Integration tests may require:

- Research PDFs in the `data/` directory.
- A valid OpenAI API key for tests that use the real language model.
- Downloaded embedding models and their dependencies.

Some integration tests make real API requests and may incur usage charges.

## Current Limitations

- Multi-column PDF reading order requires visual verification.
- Table extraction is imperfect and may require manual verification.
- Similarity retrieval can return passages that are related to a question but do not directly answer it.
- Global top-k retrieval may favor one paper when a question requires information from multiple papers.
- Cross-paper comparisons are therefore not yet consistently reliable.
- Generated citations should be checked against the original research papers.
- Conversational follow-up questions are not yet supported by the answering backend.

## Future Development

- Source-balanced retrieval for cross-paper questions.
- Structured extraction of experimental results and paper characteristics.
- Retrieval and answer-quality evaluation.
- Comparison of embedding models and retrieval configurations.
- Improved cross-paper comparison capabilities.
- Conversational question answering.