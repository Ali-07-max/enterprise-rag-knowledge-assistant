# Architecture Decisions

## ADR-001: Python 3.14
Use Python 3.14.10 for this project.

## ADR-002: uv
Use uv for Python version management and dependency locking.

## ADR-003: Qdrant
Use Qdrant for dense vector storage and retrieval.

## ADR-004: FastEmbed
Use CPU-based ONNX embeddings to avoid PyTorch and GPU requirements.

## ADR-005: SQLite for MVP
Use SQLite for application metadata to reduce infrastructure overhead.
PostgreSQL is a future production extension.

## ADR-006: BM25 and RRF
Combine keyword and semantic retrieval using Reciprocal Rank Fusion.

## ADR-007: OpenAI-compatible LLM interface
Use one client interface for local Ollama and hosted OpenAI-compatible APIs.
