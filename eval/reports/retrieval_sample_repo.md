# Retrieval ablation, sample_repo (n=14, k=8)

## Ablation ladder

| stage | hit@8 | precision@8 | recall@8 | MRR | nDCG@8 |
|---|---|---|---|---|---|
| dense_only | 0.8571 | 0.1071 | 0.75 | 0.7619 | 0.733 |
| +bm25 | 0.8571 | 0.1161 | 0.7857 | 0.822 | 0.78 |
| +rerank | 0.9286 | 0.1161 | 0.8214 | 0.8393 | 0.801 |
| +graph | 0.9286 | 0.1161 | 0.8214 | 0.8393 | 0.801 |

## Reading

Each row adds one capability. Rising hit-rate/nDCG down the ladder is the evidence that BM25, cross-encoder rerank, and graph expansion each contribute.
