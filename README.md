# Enterprise RAG Knowledge Assistant

An enterprise-oriented Retrieval-Augmented Generation (RAG) application that enables users to upload documents, retrieve relevant knowledge, ask natural-language questions, and receive evidence-grounded answers with source citations.

**Built with:** Python · FastAPI · React · TypeScript · Neon PostgreSQL · Qdrant · FastEmbed · Gemini

\<p align="center">   \<a href="[https://enterprise-rag-assistant.aabbccdot7.workers.dev](https://enterprise-rag-assistant.aabbccdot7.workers.dev)">Live Application\</a> ·   \<a href="[https://github.com/Ali-07-max/enterprise-rag-knowledge-assistant](https://github.com/Ali-07-max/enterprise-rag-knowledge-assistant)">GitHub Repository\</a> ·   \<a href="ADD_YOUR_UNLISTED_YOUTUBE_VIDEO_URL">Video Demonstration\</a> \</p>

---

## Project Overview

The Enterprise RAG Knowledge Assistant demonstrates how to build and deploy a document-grounded AI application using modern retrieval and LLM technologies.

Users can upload PDF, DOCX, and TXT documents, which are parsed, divided into searchable chunks, embedded, and indexed. Users can then ask questions about the uploaded knowledge base.

Rather than relying only on an LLM's internal knowledge, the application retrieves relevant document passages and uses them as supporting evidence for generated answers.

The system also supports deterministic conversation handling for simple interactions, source citations, and insufficient-evidence abstention.

## Live Application

- **Frontend:** Cloudflare Workers
- **Backend API:** Render
- **Metadata and chunk persistence:** Neon PostgreSQL
- **Vector database:** Qdrant Cloud
- **LLM:** Google Gemini

The deployed application uses free-tier cloud resources. Availability and response times may vary depending on provider usage limits, inactivity policies, and service availability.

## Demonstration

**Watch the project walkthrough:**

[Watch the Enterprise RAG Knowledge Assistant demonstration](ADD_YOUR_UNLISTED_YOUTUBE_VIDEO_URL)

The demonstration covers:

- Application dashboard and document library.
- Document upload and indexing.
- Natural-language question answering.
- Evidence-grounded answers and source citations.
- Handling of questions that cannot be answered from available evidence.

### Application Screenshots

Screenshots are available in `docs/screen_shots/`.

## Key Features

### Document Ingestion

- PDF, DOCX, and TXT document support.
- Text extraction and normalization.
- Configurable document chunking and overlap.
- Metadata and chunk persistence.
- Dense embedding generation using FastEmbed.
- Batched embedding and vector indexing to limit temporary memory consumption.

### Hybrid Retrieval

- Dense vector retrieval using Qdrant.
- Sparse keyword retrieval using BM25.
- Reciprocal Rank Fusion (RRF).
- Optional cross-encoder reranking.
- Preservation of retrieval-stage scoring information.

### Grounded Answer Generation

- Integration with Google Gemini and other supported LLM providers.
- Context-based answer generation.
- Source citation extraction and validation.
- Insufficient-evidence handling to reduce unsupported answers.
- Document-grounded responses rather than unrestricted generation.

### Conversation Orchestration

Simple conversational interactions such as greetings, acknowledgements, gratitude, and help requests are handled deterministically.

These interactions bypass document retrieval and unnecessary LLM generation.

Knowledge-related questions are routed through the RAG pipeline.

### Frontend

- React and TypeScript.
- Overview dashboard.
- Document upload, listing, and deletion.
- Interactive knowledge chat.
- Expandable source citations.
- Backend health indicator.
- Responsive user interface.

## System Architecture

The application separates the frontend, backend orchestration, retrieval infrastructure, persistent storage, and LLM generation.

### Architecture Diagram

```mermaid
flowchart TD
    A[React + TypeScript Frontend]
    B[FastAPI Backend]
    C[Conversation Orchestrator]
    D[Document Ingestion]
    E[Parsing and Chunking]
    F[FastEmbed Embeddings]
    G[Neon PostgreSQL]
    H[Qdrant Cloud]
    I[BM25 Retrieval]
    J[Dense Retrieval]
    K[Reciprocal Rank Fusion]
    L[Optional Cross-Encoder]
    M[Evidence-Grounded LLM]
    N[Google Gemini]
    O[Answer + Source Citations]

    A --> B
    B --> C
    C -->|Simple interactions| A
    C -->|Knowledge questions| J
    B --> D
    D --> E
    E --> F
    E --> G
    F --> H
    C --> J
    C --> I
    J --> K
    I --> K
    K --> L
    L --> M
    M --> N
    N --> O
    O --> A
```

### Document Ingestion Workflow

1. A user uploads a supported document.
2. FastAPI validates the upload.
3. The document parser extracts and normalizes text.
4. The chunking component creates metadata-preserving document chunks.
5. Document metadata and chunk contents are persisted in PostgreSQL.
6. FastEmbed generates embeddings in bounded batches.
7. Qdrant stores the corresponding vectors.
8. BM25 indexes the document chunks.
9. The document is marked ready after successful indexing.

### Question Answering Workflow

1. The conversation orchestrator classifies the incoming interaction.
2. Simple conversational requests receive deterministic responses.
3. Knowledge questions enter the retrieval pipeline.
4. Dense and BM25 retrieval identify relevant chunks.
5. Reciprocal Rank Fusion combines retrieval rankings.
6. An optional cross-encoder improves passage ranking.
7. The selected context is passed to the configured LLM.
8. The application returns a grounded answer with source citations or indicates insufficient evidence.

## Technology Stack

| Area                       | Technology                        |
| -------------------------- | --------------------------------- |
| Backend                    | Python 3.14, FastAPI              |
| Configuration              | Pydantic Settings                 |
| Package Management         | uv                                |
| Document Parsing           | PyMuPDF, python-docx              |
| Document Chunking          | Custom chunking pipeline          |
| Embeddings                 | FastEmbed, BAAI/bge-small-en-v1.5 |
| Vector Database            | Qdrant Cloud                      |
| Sparse Retrieval           | BM25                              |
| Hybrid Retrieval           | Reciprocal Rank Fusion            |
| Reranking                  | FastEmbed Cross-Encoder           |
| Metadata and Chunk Storage | Neon PostgreSQL                   |
| Local Metadata Storage     | SQLite                            |
| LLM Integration            | Google Gemini, Ollama, OpenAI     |
| Frontend                   | React, TypeScript, Vite           |
| Styling                    | Tailwind CSS                      |
| Icons                      | Lucide React                      |
| Frontend Deployment        | Cloudflare Workers                |
| Backend Deployment         | Render                            |

## Cloud Deployment Architecture

The deployed application uses independently managed cloud services.

| Component       | Platform           | Responsibility                                  |
| --------------- | ------------------ | ----------------------------------------------- |
| Frontend        | Cloudflare Workers | User interface and static application assets    |
| Backend         | Render             | FastAPI endpoints and application orchestration |
| PostgreSQL      | Neon               | Document metadata and persistent chunk storage  |
| Vector Database | Qdrant Cloud       | Document embeddings and semantic retrieval      |
| LLM             | Google Gemini      | Evidence-grounded answer generation             |

The application also supports local development using SQLite and a local Qdrant instance.

## Local Development

### Prerequisites

- Python 3.14
- uv
- Node.js and npm
- Docker Desktop or Docker-compatible environment
- Qdrant
- Credentials for your selected LLM provider

### 1. Clone the repository

```bash
git clone https://github.com/Ali-07-max/enterprise-rag-knowledge-assistant.git

cd enterprise-rag-knowledge-assistant
```

### 2. Install backend dependencies

```bash
uv sync
```

### 3. Configure environment variables

Create your local environment file:

```bash
cp .env.example .env
```

Configure the required settings for your local environment.

Never commit real API keys, passwords, database connection strings, or production credentials.

### 4. Start Qdrant

```bash
docker compose up -d
```

The local configuration uses Qdrant at:

```text
http://localhost:6333
```

### 5. Start the backend

```bash
uv run uvicorn enterprise_rag.main:app \
    --host 127.0.0.1 \
    --port 8000 \
    --reload
```

Backend health endpoint:

```text
http://localhost:8000/healthz
```

Interactive API documentation:

```text
http://localhost:8000/docs
```

### 6. Install frontend dependencies

Open another terminal:

```bash
cd frontend

npm install
```

### 7. Start the frontend

```bash
npm run dev
```

Open:

```text
http://localhost:5173
```

The Vite development server proxies API requests to the local FastAPI backend.

## API Endpoints

| Method | Endpoint                          | Description                   |
| ------ | --------------------------------- | ----------------------------- |
| GET    | `/healthz`                        | Backend health check          |
| GET    | `/api/v1/documents`               | List registered documents     |
| POST   | `/api/v1/documents`               | Upload and index a document   |
| GET    | `/api/v1/documents/{document_id}` | Retrieve document details     |
| DELETE | `/api/v1/documents/{document_id}` | Delete a document             |
| POST   | `/api/v1/chat`                    | Ask a knowledge-base question |

## Testing and Code Quality

Run backend lint checks:

```bash
uv run ruff check src tests
```

Run backend tests:

```bash
uv run pytest
```

Run frontend production build:

```bash
cd frontend
npm run build
```

Run frontend lint:

```bash
npm run lint
```

The project includes unit and integration tests for document ingestion, storage, retrieval, conversation orchestration, chat behavior, and citation-related functionality.

## Project Documentation

Additional technical documentation:

- `ARCHITECTURE.md` — System architecture.
- `DECISIONS.md` — Architecture and engineering decisions.
- `HANDOFF.md` — Project handoff and implementation context.
- `docs/` — Supporting technical documentation and screenshots.

## Security Considerations

This project is an engineering portfolio demonstration, not a fully secured multi-user enterprise deployment.

Before production use with sensitive organizational documents, additional controls should be implemented, including authentication, authorization, tenant isolation, protected document operations, secure credential management, and appropriate audit logging.

Uploaded document contents must be treated as untrusted input.

## Future Improvements

- Pre-generation evidence-sufficiency gate.
- Retrieval and answerability evaluation using manually reviewed ground truth.
- Authentication and role-based access control.
- Document-level authorization and tenant isolation.
- Asynchronous document ingestion and processing status updates.
- Improved ingestion recovery after unexpected server termination.
- More comprehensive evaluation of retrieval quality and grounded answer correctness.
- Production memory and performance optimization.

## License

Choose an appropriate license before distributing or reusing the project. Until a license is added, the repository should not be treated as granting general permission to reuse its source code.

---

**Developed as an AI Engineering portfolio project.**

GitHub: [https://github.com/Ali-07-max/enterprise-rag-knowledge-assistant](https://github.com/Ali-07-max/enterprise-rag-knowledge-assistant)
