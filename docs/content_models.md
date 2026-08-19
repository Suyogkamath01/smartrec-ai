# Content representations and content-based recommendation

Phase 4 adds metadata-driven item representations and a content recommender. Item documents combine title, genres, and tags. Timestamped tags are filtered at the training cutoff before vectorisation, so future metadata cannot leak into offline evaluation.

## Encoders

### TF-IDF

The default CPU path uses sublinear TF-IDF with Unicode accent stripping, configurable vocabulary size, minimum document frequency, and unigrams/bigrams. It produces a sparse matrix and exact cosine similar-item search.

### Sentence Transformers

An optional `SentenceTransformerTextEncoder` adapter supports open checkpoints such as `sentence-transformers/all-MiniLM-L6-v2`. It is not part of the default install or executed demo because it requires the heavyweight `[models]` extra and model download. The adapter can be selected with:

```bash
python scripts/train_content.py --config configs/demo.yaml --encoder sentence_transformer
```

No transformer result is claimed until that command is executed.

## Content recommender

`ContentBasedRecommender` builds a weighted user profile from training interactions, scores item-document similarity, excludes consumed items, supports unknown-user popularity fallback, returns similar items, and explains recommendations using the most similar consumed item.

```bash
make train-content
```

## Executed demo result

The deterministic sample run evaluated 741 users. TF-IDF achieved:

| Metric | Value |
| --- | ---: |
| NDCG@10 | 0.0133 |
| Recall@10 | 0.0127 |
| Coverage | 0.1152 |
| Novelty | 13.5576 |
| Long-tail exposure | 0.4359 |
| Latency p95 | 12.90 ms |

Compared with the Phase 3 popularity baseline, content retrieval has lower relevance on this demo split but substantially broader catalogue and long-tail exposure. This is evidence for hybrid blending and diversity-aware reranking, not a claim that content alone is the best final model.
