# Retrieval Benchmark Results

## Environment

- Corpus: 8 document chunks
- Evaluation questions: 8
- Evaluation cutoff: 5
- Embedding model: BAAI/bge-small-en-v1.5
- Reranker: Xenova/ms-marco-MiniLM-L-6-v2
- Hardware: CPU-based development environment

## Measured Results

| Configuration | Recall@5 | Precision@5 | MRR@10 | nDCG@5 | Latency |
|---|---:|---:|---:|---:|---:|
| Dense | 0.875 | 0.250 | 0.8958 | 0.8750 | 87.25 ms |
| BM25 | 0.750 | 0.225 | 0.6458 | 0.6594 | 0.65 ms |
| Hybrid RRF | 0.750 | 0.225 | 0.7262 | 0.7117 | 87.99 ms |
| Hybrid + Reranking | 0.875 | 0.250 | 0.8333 | 0.8314 | 1077.77 ms |

## Stage Latency

| Stage | Average |
|---|---:|
| Dense embedding and search | 87.25 ms |
| BM25 | 0.65 ms |
| RRF fusion | 0.10 ms |
| Cross-encoder reranking | 989.77 ms |

## Observations

1. Dense retrieval is the strongest measured standalone baseline.
2. BM25 is inexpensive but has lower ranking quality.
3. RRF improves MRR over BM25 but does not outperform dense retrieval.
4. Reranking improves the hybrid RRF results.
5. CPU reranking introduces substantial additional latency.
6. The troubleshooting evaluation case remains outside the top-five results.

## Engineering Decisions

- Keep reranking configurable.
- Retain dense and BM25 retrieval as independently testable components.
- Do not claim that hybrid retrieval universally outperforms dense search.
- Re-evaluate retrieval configurations using a larger dataset.
- Measure latency after model warm-up and across repeated runs.

## Limitations

This is an exploratory benchmark, not a production performance claim.

The corpus is small and consists of only a few documents.
The dataset contains eight questions and manually selected relevant
chunk IDs.

Results are hardware-dependent and should not be generalized.
The evaluation measures retrieval quality, not answer faithfulness.
