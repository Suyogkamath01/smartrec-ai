# Baseline modelling

Phase 3 establishes a common `BaseRecommender` contract with `fit`, `recommend`, `score`, `explain`, `save`, and `load`. Every baseline returns scored recommendations and excludes the user’s training-history items.

## Implemented baseline families

| Family | Implementation | Research role |
| --- | --- | --- |
| Random | Deterministic pseudo-random scores | Lower-bound sanity check |
| Popularity | Global interaction count | Strong non-personalised baseline |
| Trending | Exponential timestamp decay | Recency-sensitive non-personalised baseline |
| Category popularity | Genre-affinity adjustment | Metadata-aware baseline |
| User-user CF | Sparse cosine neighbourhoods | Local collaborative signal |
| Item-item CF | Sparse item similarity graph | Item-centric collaborative signal |
| Matrix factorisation | Sparse TruncatedSVD | Latent collaborative representation |
| BPR | Pairwise implicit-feedback optimisation | Ranking-oriented latent model |
| ALS | Confidence-weighted implicit ALS | Alternating least-squares baseline |

Content filtering is intentionally separated into Phase 4, where text representations can be compared independently and then combined in a hybrid model.

Phase 5 adds a weighted hybrid over matrix factorisation, TF-IDF content similarity, popularity, and recency-sensitive trending signals. It also adds explicit onboarding cold-start handling for new users and metadata-only semantic retrieval for new items. See [hybrid_and_cold_start.md](hybrid_and_cold_start.md) for the design and executed demo result.

Phase 6 adds a separate two-tower retrieval stage with sampled pairwise training and exact/FAISS-compatible vector search. Its candidate-pool evaluation is intentionally separate from top-10 ranking; see [retrieval.md](retrieval.md).

Phase 7 adds grouped learning-to-rank over retrieved candidates. Features and labels are built from chronological training/validation boundaries, with an optional LightGBM LambdaMART backend and a deterministic pairwise CPU fallback. See [ranking.md](ranking.md).

Phase 8 adds an interpretable higher-order session-transition model with live session state and next-item replay evaluation. See [sequential_models.md](sequential_models.md).

Phase 9 adds MMR diversity reranking, novelty and serendipity measurement, catalogue-exposure proxies, category balancing, and grounded explanation composition. See [diversity_and_explainability.md](diversity_and_explainability.md).

## Computational boundary

The checked-in baseline runner uses the deterministic 100k-interaction sample for CPU reproducibility. The full 25M-row split exists under generated data artifacts, but full baseline training is a separate resource-controlled experiment. This avoids presenting a small demo run as a full-benchmark result.

```bash
make sample-data
make train-baselines
```

Models are serialized under `models/baselines/` and result artifacts under `reports/baselines/`.
