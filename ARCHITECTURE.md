# Architecture

## MVP Architecture

FastAPI
  -> Document Ingestion
  -> Parsing and Chunking
  -> FastEmbed
  -> Qdrant Vector Storage

Question Answering
  -> Dense Retrieval
  -> BM25 Retrieval
  -> Reciprocal Rank Fusion
  -> Cross-Encoder Reranking
  -> Evidence Selection
  -> LLM Generation
  -> Citation Verification

## Storage

SQLite:
- Documents
- Document versions
- Ingestion status
- Source metadata

Qdrant:
- Dense vectors
- Searchable chunk payloads
- Retrieval metadata

## Future Production Extensions

- PostgreSQL
- Redis and Celery
- Multi-tenant authorization
- OpenTelemetry
- Production object storage
