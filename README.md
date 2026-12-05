# LitReview AI

An AI-powered research assistant designed to help researchers explore academic papers, retrieve relevant information, and generate answers grounded in scientific literature.

The application uses Retrieval-Augmented Generation (RAG) to answer questions based on indexed research papers, providing source and page references alongside generated answers.

## Features

- PDF extraction using Unstructured with high-resolution layout analysis.
- Text extraction with page-level metadata preservation.
- Text chunking with overlapping sections.
- Local semantic embeddings using `all-MiniLM-L6-v2`.
- Persistent vector storage using ChromaDB.
- Semantic retrieval of relevant paper excerpts.
- Answer generation using OpenAI models.
- Structured responses using Pydantic.
- Source citations with paper names and page numbers.
- Insufficient-evidence handling to reduce unsupported answers.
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

This executes the ingestion pipeline:

1. Extract PDF elements and metadata.
2. Split extracted text into chunks.
3. Generate embeddings.
4. Store chunks and metadata in persistent ChromaDB.

The vector database is stored locally in `vector_db/`.

Run the ingestion pipeline again when adding new research papers.

## Launching the Application

After indexing your research papers, launch the Gradio interface:

```bash
python -m ui.gradio_app
```

Open the local URL printed in your terminal, usually:

```text
http://127.0.0.1:7860
```

The interface provides:

- A conversation panel for asking questions.
- Generated answers with source citations.
- A retrieved-context panel displaying the relevant paper excerpts.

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
- A valid OpenAI API key.
- Downloaded embedding models and their dependencies.

Some integration tests make real API requests and may incur usage charges.

## Current Limitations

- Multi-column PDF reading order requires visual verification.
- Table extraction is imperfect and may require manual verification.
- Similarity retrieval can return passages that are related to a question but do not directly answer it.
- Generated citations should be checked against the original research papers.
- Conversational follow-up questions are not yet supported by the answering backend.

## Future Development

- Document uploading and indexing through the interface.
- Deployment on Hugging Face Spaces.
- Structured extraction of experimental results and paper characteristics.
- Cross-paper comparisons.
- Retrieval and answer-quality evaluation.
- Comparison of embedding models and retrieval configurations.
- Conversational question answering.
