# Retrieval Evaluation

## Objective

Compare four retrieval configurations against the same labeled questions.

1. Dense vector retrieval
2. BM25 keyword retrieval
3. Dense + BM25 + Reciprocal Rank Fusion
4. Dense + BM25 + RRF + Cross-Encoder reranking

## Metrics

- Recall@K: fraction of relevant chunks retrieved.
- Precision@K: fraction of the first K positions that are relevant.
- MRR@10: reciprocal rank of the first relevant result.
- nDCG@K: ranking quality with discounted positions.

## Ground Truth

Each evaluation case contains:

- Unique case ID
- Question
- Relevant chunk IDs

Relevant chunk IDs must be selected by inspecting source passages.
Do not label a chunk relevant merely because its filename matches.

## Running the benchmark

    uv run python scripts/evaluate_retrieval.py \
        --dataset data/evaluation.json \
        --output data/evaluation_report.json

## Important Limitations

- Evaluation is meaningful only when ground-truth labels are accurate.
- Current metrics use binary relevance.
- This benchmark evaluates retrieval, not answer faithfulness.
- Results depend on the indexed corpus and embedding model.
- Use identical questions and ground-truth labels for every configuration.
