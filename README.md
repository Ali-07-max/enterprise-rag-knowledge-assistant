# Enterprise RAG Knowledge Assistant

An enterprise-oriented Retrieval-Augmented Generation (RAG) application
for ingesting documents, retrieving relevant knowledge, generating
grounded answers, and returning verified source citations.

## Features

### Backend
- FastAPI application with document and chat APIs.
- PDF, DOCX, and TXT document ingestion.
- Configurable document chunking.
- Embeddings using BAAI/bge-small-en-v1.5.
- Qdrant dense vector retrieval.
- BM25 sparse keyword retrieval.
- Reciprocal Rank Fusion (RRF) hybrid retrieval.
- Optional cross-encoder reranking.
- SQLite document registry and chunk metadata.
- Grounded LLM answer generation.
- Citation extraction, validation, and normalization.
- Gemini and Ollama provider configurations.

### Frontend
- React and TypeScript.
- Overview dashboard.
- Document upload, listing, and deletion.
- Interactive RAG chat.
- Expandable source citations.
- Backend health indicator.

### Evaluation and testing
- Retrieval evaluation metrics.
- Unit tests for ingestion, storage, retrieval, and chat.
- Citation validation and prompt-injection-related tests.

## Technology Stack

| Area | Technology |
|---|---|
| Backend | Python 3.14, FastAPI |
| Configuration | Pydantic Settings |
| Package management | uv |
| Vector database | Qdrant |
| Metadata storage | SQLite |
| Embeddings | FastEmbed |
| Sparse retrieval | BM25 |
| Hybrid fusion | Reciprocal Rank Fusion |
| Reranking | Cross-encoder |
| LLM integration | OpenAI-compatible API |
| Frontend | React, TypeScript, Vite |
| Styling | Tailwind CSS |
| Icons | Lucide React |

## Architecture

The frontend communicates with the FastAPI backend.

The backend handles document ingestion, retrieval, reranking,
and LLM generation. The LLM provider is selected through backend
configuration.

The current local Docker Compose configuration provides Qdrant.
The application and frontend can run locally during development.

See:
- `ARCHITECTURE.md`
- `DECISIONS.md`
- `docs/`
- `HANDOFF.md`

## Prerequisites

- Python 3.14
- uv
- Node.js and npm
- Docker Desktop or a Docker-compatible environment
- Qdrant
- An LLM provider: Gemini or Ollama

## Local Development

### 1. Clone and enter the project

```bash
git clone <repository-url>
cd Rag-project