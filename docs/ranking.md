# Candidate learning-to-rank

Phase 7 adds the second stage of the recommendation architecture. It consumes Phase 6 candidate sets and learns a grouped ranking function using labels from the next chronological validation window. The final test window remains untouched until evaluation.

## Features

The feature builder computes training-cutoff-only features for each user-item candidate:

- two-tower retrieval score and retrieval rank;
- semantic content similarity from the user's history;
- item popularity, mean rating, recency, and long-tail prior;
- user activity and mean rating;
- genre affinity and current-context genre match;
- category frequency and novelty within the candidate set;
- metadata completeness;
- cyclical hour/day context and session length.

MovieLens does not contain purchases, clicks, devices, or conversion events. Those features are represented as extension points rather than fabricated values.

## Ranker backends

The preferred backend is LightGBM LambdaMART when the optional dependency is installed. The default CPU environment uses a deterministic pairwise logistic ranker instead. Both implement the same interface and expose feature importance. A configurable retrieval-prior blend acts as a conservative residual ranker: it preserves candidate-generation signal while allowing learned features to reorder candidates.

The pairwise objective samples positive and negative candidates within each user group and optimises the score margin. Users without both positive and negative retrieved candidates are excluded from ranker fitting and counted through the recorded training-group statistics.

## Executed demo

```bash
make train-ranker
```

The model trained on 17,200 candidate rows from 344 validation-user groups, with a positive rate of 4.55%. The optional LightGBM dependency was not installed, so the actual backend was `pairwise_linear`.

| Model | NDCG@10 | Recall@10 | Coverage | p95 latency |
| --- | ---: | ---: | ---: | ---: |
| Phase 6 raw retriever | 0.0504 | 0.0370 | 0.1717 | 1.05 ms |
| Phase 7 conservative ranker | 0.0429 | 0.0301 | 0.1620 | 3.18 ms |

The ranker did not improve the point estimate on this demo test window. That result is retained rather than hidden: the validation-trained features show distribution shift and the pairwise fallback is weaker than the raw retrieval order. Prior sensitivity measured NDCG@10 values of 0.0368, 0.0415, 0.0459, 0.0485, and 0.0504 for retrieval-prior weights 0.00, 0.25, 0.50, 0.75, and 1.00 respectively. This motivates future work on better negative sampling, LambdaMART with the optional dependency, calibration, and a larger event-rich benchmark.

## Artifacts

- `reports/ranking/learning_to_rank.json` — temporal test metrics, training groups, feature importances, and prior sensitivity;
- `reports/ranking/learning_to_rank_examples.json` — ranked recommendations and feature-based explanation;
- `reports/ranking/ranking_comparison.csv` — comparison with earlier baselines and hybrid results;
- `models/ranking/learning_to_rank.pkl` — serialized two-stage ranker.
